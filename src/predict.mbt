///|
/// The caller selects a single regression value or class score per input.
pub fn[T] predict_batch(
  rows : Array[T],
  predict : (Array[T]) -> Array[Double] raise LimeError,
) -> Array[Double] raise LimeError {
  guard !rows.is_empty() else { raise InvalidInput("empty batch") }
  let scores = predict(rows)
  guard scores.length() == rows.length() else {
    raise InvalidInput("expected one score per row")
  }
  for score in scores {
    guard score.is_finite() else { raise InvalidInput("non-finite score") }
  }
  scores
}
