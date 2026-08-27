from flask import Flask, render_template, request

from model_service import predict_by_vote, predict_news

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    title = request.form.get("title", "").strip()
    text = request.form.get("text", "").strip()
    error = None
    result = vote = None

    if not title and not text:
        error = "Add a headline or article body to classify."
    else:
        result = predict_news(title, text)
        vote = predict_by_vote(title, text)

    return render_template(
        "index.html",
        title=title,
        text=text,
        result=result,
        vote=vote,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)
