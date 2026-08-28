import NEWS_MODEL from './model/news-model.json' with { type: 'json' }

const URL_PATTERN = /https?:\/\/\S+|www\.\S+/g
const NON_WORD_PATTERN = /[^\p{L}\p{N}_\s']/gu
const WHITESPACE_PATTERN = /\s+/g
const TOKEN_PATTERN = /[\p{L}\p{N}_]{2,}/gu
const COMBINING_MARK_PATTERN = /[\u0300-\u036f]/g

function cleanText(value: string): string {
  const normalized = value.normalize('NFKC').replace(URL_PATTERN, ' ').replace(NON_WORD_PATTERN, ' ')
  return normalized.replace(WHITESPACE_PATTERN, ' ').trim().toLowerCase()
}

function tokenize(text: string): string[] {
  const stripped = text.normalize('NFKD').replace(COMBINING_MARK_PATTERN, '')
  return stripped.match(TOKEN_PATTERN) ?? []
}

function bumpCount(counts: Map<string, number>, term: string) {
  counts.set(term, (counts.get(term) ?? 0) + 1)
}

function vectorize(title: string, body: string): Map<number, number> {
  const tokens = tokenize(cleanText(`${title} ${body}`))
  const counts = new Map<string, number>()
  for (let i = 0; i < tokens.length; i++) {
    bumpCount(counts, tokens[i])
    if (i + 1 < tokens.length) bumpCount(counts, `${tokens[i]} ${tokens[i + 1]}`)
  }

  const vocabulary: Record<string, number> = NEWS_MODEL.vocabulary
  const idf: number[] = NEWS_MODEL.idf
  const features = new Map<number, number>()
  let sumSquares = 0
  for (const [term, count] of counts) {
    const index = vocabulary[term]
    if (index === undefined) continue
    const value = (1 + Math.log(count)) * idf[index]
    features.set(index, value)
    sumSquares += value * value
  }

  if (sumSquares > 0) {
    const norm = Math.sqrt(sumSquares)
    for (const [index, value] of features) features.set(index, value / norm)
  }
  return features
}

function scoreLinear(spec: { weights: number[]; bias: number }, features: Map<number, number>): number {
  let score = spec.bias
  for (const [index, value] of features) score += spec.weights[index] * value
  return score > 0 ? 1 : 0
}

type TreeNode =
  | { leaf: true; class: number }
  | { leaf: false; feature: number; threshold: number; left: number; right: number }

function scoreTree(spec: { nodes: TreeNode[] }, features: Map<number, number>): number {
  let node = spec.nodes[0]
  while (!node.leaf) {
    const value = features.get(node.feature) ?? 0
    node = spec.nodes[value <= node.threshold ? node.left : node.right]
  }
  return node.class
}

function scoreModel(name: string, features: Map<number, number>): number {
  const spec = (NEWS_MODEL.models as Record<string, any>)[name]
  return spec.kind === 'tree' ? scoreTree(spec, features) : scoreLinear(spec, features)
}

export default async (req: Request) => {
  if (req.method !== 'POST') {
    return new Response('Method Not Allowed', { status: 405 })
  }

  const body = await req.json().catch(() => null)
  const title = typeof body?.title === 'string' ? body.title.trim() : ''
  const text = typeof body?.text === 'string' ? body.text.trim() : ''

  if (!title && !text) {
    return Response.json({ error: 'Add a headline or article body to classify.' }, { status: 400 })
  }

  const features = vectorize(title, text)

  const predictions: Record<string, number> = {}
  for (const name of NEWS_MODEL.modelOrder) {
    predictions[name] = scoreModel(name, features)
  }

  const trueScore = Object.values(predictions).reduce((sum, value) => sum + value, 0)
  const decision = trueScore >= 3 ? 'True' : trueScore <= 1 ? 'Fake' : 'Uncertain'

  const bestModel = NEWS_MODEL.bestModel
  const bestPrediction = predictions[bestModel]

  return Response.json({
    result: {
      model: bestModel,
      f1Score: (NEWS_MODEL.scores as Record<string, number>)[bestModel],
      prediction: bestPrediction,
      label: bestPrediction ? 'True' : 'Fake',
    },
    vote: {
      predictions,
      trueScore,
      decision,
    },
  })
}

export const config = {
  path: '/predict',
  method: 'POST',
}
