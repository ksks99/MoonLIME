///|
fn main {
  // Standard LARS-LASSO path demo.
  let x = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
  let y = [1.0, 0.5, -0.25]
  let path = @base.lars_path(
    x,
    y,
    path_method=@base.LarsMethod::Lasso,
    fit_intercept=false,
    normalize=false,
  ) catch {
    _ => abort("lars path failed")
  }
  println(
    "LARS path steps: \{path.n_iter}, alpha count: \{path.alphas.length()}",
  )
  // Custom model_regressor demo.
  let regressor = @base.ModelRegressor::new((design, _scores, _weights) => {
    guard !design.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty design")
    }
    let width = design[0].length()
    let fit : @surrogate.Fit = {
      coefficients: Array::make(width, 0.0),
      intercept: 1.5,
      weighted_r2: 1.0,
    }
    fit
  })
  let training = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
  let explainer = @tab.LimeTabularExplainer::new(
    training,
    mode=@lime.Mode::Classification,
    feature_names=["a", "b"],
    class_names=["neg", "pos"],
    discretize_continuous=false,
    seed=2UL,
  ) catch {
    _ => abort("explainer setup failed")
  }
  let predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !rows.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    rows.map(row => {
      let probability = 0.5 + 0.1 * row[0] - 0.1 * row[1]
      [1.0 - probability, probability]
    })
  }
  let explanation = explainer.explain_instance(
    [1.0, 0.0],
    predict,
    labels=[1],
    num_features=2,
    num_samples=20,
    model_regressor=Some(regressor),
  ) catch {
    _ => abort("custom regressor explanation failed")
  }
  println(
    "Custom regressor intercept: \{explanation.explanations[0].intercept}",
  )
  // SP-LIME representative selection demo.
  let picked = @submod.submodular_pick([explanation, explanation], 1) catch {
    _ => abort("submodular pick failed")
  }
  println("SP-LIME selected count: \{picked.selected_indices.length()}")
  for index in picked.selected_indices {
    println("  selected index: \{index}")
  }
}
