const form = document.getElementById('editor')
const errorEl = document.getElementById('error')
const resultsEl = document.getElementById('results')
const button = form.querySelector('button')

function emptyState() {
  return '<div class="empty-state"><span>01</span><p>Your classification will appear here.</p></div>'
}

function renderResults(result, vote) {
  const votesHtml = Object.entries(vote.predictions)
    .map(([name, prediction]) => {
      const dotClass = prediction ? 'on' : 'off'
      const label = prediction ? 'TRUE' : 'FAKE'
      return `<li><span>${name}</span><b class="dot ${dotClass}">${label}</b></li>`
    })
    .join('')

  resultsEl.innerHTML = `
    <div class="verdict ${result.label.toLowerCase()}">
      <p class="kicker">BEST MODEL / ${result.model}</p>
      <strong>${result.label}</strong>
      <p>F1 score ${result.f1Score.toFixed(3)} on the held-out test set.</p>
    </div>
    <div class="vote-panel">
      <div class="panel-heading"><span>Ensemble read</span><b>${vote.trueScore}/4 true votes</b></div>
      <div class="vote-decision ${vote.decision.toLowerCase()}">${vote.decision}</div>
      <ul>${votesHtml}</ul>
    </div>
  `
}

form.addEventListener('submit', async (event) => {
  event.preventDefault()
  errorEl.hidden = true

  const title = form.title.value.trim()
  const text = form.text.value.trim()
  if (!title && !text) {
    errorEl.textContent = 'Add a headline or article body to classify.'
    errorEl.hidden = false
    return
  }

  button.disabled = true
  try {
    const response = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, text }),
    })
    const data = await response.json()

    if (!response.ok) {
      errorEl.textContent = data.error || 'Something went wrong. Try again.'
      errorEl.hidden = false
      resultsEl.innerHTML = emptyState()
      return
    }

    renderResults(data.result, data.vote)
  } catch {
    errorEl.textContent = 'Could not reach the classifier. Try again.'
    errorEl.hidden = false
  } finally {
    button.disabled = false
  }
})
