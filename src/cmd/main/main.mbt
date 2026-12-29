///|
/// End-to-end demo: a numeric tabular explanation and a token-mask explanation.
fn main {
  let background = [
    [0.0, 0.0],
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [2.0, 0.0],
    [0.0, 2.0],
    [2.0, 2.0],
    [1.0, 2.0],
    [2.0, 1.0],
    [0.5, 0.5],
    [1.5, 0.5],
    [0.5, 1.5],
    [1.5, 1.5],
    [0.2, 0.8],
    [0.8, 0.2],
    [1.2, 1.8],
    [1.8, 1.2],
    [0.3, 0.3],
    [0.7, 0.7],
    [1.1, 1.1],
  ]
  let tabular_predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(row => 1.0 + 5.0 * row[0] - 1.5 * row[1])
  }
  let config : @lime.Config = { samples: 1000, max_features: 2, seed: 42UL, }
  let tabular_exp = @tabular.explain(
    [0.8, 0.4],
    background,
    tabular_predict,
    config~,
  ) catch {
    _ => abort("Tabular explanation failed")
  }
  println("Tabular explanation (model_score=\{tabular_exp.model_score})")
  for feature in tabular_exp.features {
    println("  \{feature.label}: \{feature.weight}")
  }
  let tokens = ["我", "爱", "编程"]
  let text_predict = fn(
    rows : Array[String],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(text => if text.contains("编程") { 2.0 } else { 0.0 })
  }
  let text_exp = @text.explain(tokens, text_predict, separator="", config~) catch {
    _ => abort("Text explanation failed")
  }
  println("Text explanation (model_score=\{text_exp.model_score})")
  for feature in text_exp.features {
    println("  \{feature.label}: \{feature.weight}")
  }
}
