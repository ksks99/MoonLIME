///|
fn example_sigmoid(value : Double) -> Double {
  1.0 / (1.0 + @math.exp(-value))
}

///|
fn main {
  let explainer = @txt.LimeTextExplainer::new(
    class_names=["neg", "pos"],
    bow=true,
    seed=7UL,
  ) catch {
    _ => abort("failed to build text explainer")
  }
  let predict = fn(
    texts : Array[String],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !texts.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    texts.map(text => {
      let score = if text.contains("good") { 1.5 } else { 0.0 }
      let probability = example_sigmoid(score)
      [1.0 - probability, probability]
    })
  }
  let result = explainer.explain_instance(
    "good movie very good",
    predict,
    labels=[1],
    num_features=2,
    num_samples=200,
  ) catch {
    _ => abort("failed to explain text")
  }
  println("Text explanation:")
  let listed = result.as_list(label=1, positions=true) catch {
    _ => abort("example export failed")
  }
  for pair in listed {
    println("  \{pair.0}: \{pair.1}")
  }
  let spans = result.highlight_spans(label=1) catch {
    _ => abort("example export failed")
  }
  println("Highlight spans: \{spans.length()}")
  let html = result.highlight_html(label=1) catch {
    _ => abort("example export failed")
  }
  println("Highlight HTML length: \{html.length()}")
}
