///|
fn example_sigmoid(value : Double) -> Double {
  1.0 / (1.0 + @math.exp(-value))
}

///|
fn main {
  let training = [
    [0.0, 0.0],
    [1.0, 0.0],
    [2.0, 0.0],
    [3.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [2.0, 1.0],
    [3.0, 1.0],
    [0.0, 2.0],
    [1.0, 2.0],
    [2.0, 2.0],
    [3.0, 2.0],
    [0.0, 3.0],
    [1.0, 3.0],
    [2.0, 3.0],
    [3.0, 3.0],
  ]
  let explainer = @tab.LimeTabularExplainer::new(
    training,
    mode=@lime.Mode::Classification,
    feature_names=["x", "y"],
    class_names=["neg", "pos"],
    discretize_continuous=true,
    discretizer=@discretize.DiscretizerKind::Quartile,
    seed=42UL,
  ) catch {
    _ => abort("failed to build explainer")
  }
  let predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !rows.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    rows.map(row => {
      let probability = example_sigmoid(1.0 + 2.0 * row[0] - row[1])
      [1.0 - probability, probability]
    })
  }
  let result = explainer.explain_instance(
    [1.0, 1.0],
    predict,
    labels=[1],
    num_features=2,
    num_samples=300,
  ) catch {
    _ => abort("failed to explain instance")
  }
  println("Tabular explanation for class \{result.available_labels()[0]}:")
  let listed = result.as_list(label=1) catch {
    _ => abort("example export failed")
  }
  for pair in listed {
    println("  \{pair.0}: \{pair.1}")
  }
  let svg = result.as_svg(label=1) catch { _ => abort("example export failed") }
  println("SVG length: \{svg.length()}")
}
