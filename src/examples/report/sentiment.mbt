///|
// Multinomial naive Bayes on a small, balanced, pre-tokenized teaching corpus.
// Add one count per vocabulary item and ignore tokens outside the vocabulary.
fn train_sentiment() -> (String) -> Double {
  let corpus = [
    ["剧情 拖沓", "表演 生硬", "结尾 失望", "节奏 拖沓"],
    ["剧情 精彩", "表演 自然", "结尾 精彩", "节奏 流畅"],
  ]
  let counts : Map[String, Array[Int32]] = Map([])
  let totals = [0, 0]
  for k in 0..<2 {
    for document in corpus[k] {
      for part in document.split(" ") {
        let word = part.to_owned()
        let pair = counts.get(word).unwrap_or([0, 0])
        pair[k] += 1
        counts[word] = pair
        totals[k] += 1
      }
    }
  }
  fn(sentence) {
    let mut odds = 1.0
    for part in sentence.split(" ") {
      if counts.get(part.to_owned()) is Some(pair) {
        odds *= (pair[1] + 1).to_double() /
          (pair[0] + 1).to_double() *
          (totals[0] + counts.length()).to_double() /
          (totals[1] + counts.length()).to_double()
      }
    }
    odds / (1.0 + odds)
  }
}

///|
fn review_result() -> @text.TextExplanation raise @lime.LimeError {
  let predict = train_sentiment()
  let explainer = @text.LimeTextExplainer::new(
    class_names=["负面", "正面"],
    seed=42UL,
  )
  explainer.explain_instance(
    "剧情 精彩 表演 自然 节奏 拖沓",
    texts => {
      texts.map(t => {
        let p = predict(t)
        [1.0 - p, p]
      })
    },
    labels=[1],
    num_features=6,
    num_samples=1000,
  )
}
