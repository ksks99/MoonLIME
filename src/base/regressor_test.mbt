///|
fn reg_close(
  actual : Double,
  expected : Double,
  tolerance : Double,
) -> Unit raise {
  assert_true(abs_double(actual - expected) <= tolerance)
}

///|
fn reg_invalid(run : () -> Unit raise @lime.LimeError) -> Unit raise {
  let rejected = try {
    run()
    false
  } catch {
    @lime.LimeError::InvalidInput(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
test "custom model_regressor controls final surrogate fit" {
  let data = [[1.0, 2.0], [2.0, 1.0], [3.0, 0.0], [0.5, 2.5]]
  let labels = data.map(row => [row[0] + 2.0 * row[1]])
  let distances = [0.0, 0.5, 1.0, 0.8]
  let calls = [0]
  let regressor = @base.ModelRegressor::new((design, scores, weights) => {
    guard !design.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty design")
    }
    calls[0] += 1
    let width = design[0].length()
    let coefficients = Array::make(width, 0.0)
    for j in 0..<width {
      coefficients[j] = if j % 2 == 0 { 0.25 } else { -0.5 }
    }
    let fit : @surrogate.Fit = {
      coefficients,
      intercept: 2.0,
      weighted_r2: 0.75,
    }
    ignore((scores, weights))
    fit
  })
  let explanation = @base.explain_instance_with_data(
    data,
    labels,
    distances,
    0,
    2,
    feature_names=["a", "b"],
    kernel=@base.Kernel::Gaussian(2.0),
    feature_selection=@lime.FeatureSelection::AllFeatures,
    alpha=1.0,
    model_regressor=Some(regressor),
  )
  assert_eq(calls[0], 1)
  assert_eq(explanation.features.length(), 2)
  assert_eq(explanation.features[0].index, 1)
  reg_close(explanation.features[0].weight, -0.5, 1.0e-12)
  assert_eq(explanation.features[1].index, 0)
  reg_close(explanation.features[1].weight, 0.25, 1.0e-12)
  reg_close(explanation.intercept, 2.0, 1.0e-12)
  reg_close(explanation.weighted_r2, 0.75, 1.0e-12)
  reg_close(explanation.local_score, 2.0 + 0.25 - 1.0, 1.0e-12)
  reg_close(explanation.model_score, labels[0][0], 1.0e-12)
  let selected = @base.explain_instance_with_data(
    data,
    labels,
    distances,
    0,
    1,
    kernel=@base.Kernel::Gaussian(2.0),
    feature_selection=@lime.FeatureSelection::ForwardSelection,
    alpha=1.0,
    model_regressor=Some(regressor),
  )
  assert_eq(selected.features.length(), 1)
  assert_eq(calls[0], 2)
}

///|
test "custom model_regressor output and errors are validated" {
  let data = [[1.0, 2.0], [2.0, 1.0], [3.0, 0.0]]
  let labels = data.map(row => [row[0] + row[1]])
  let distances = [0.0, 0.5, 1.0]
  let malformed = @base.ModelRegressor::new((design, scores, weights) => {
    guard !design.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty design")
    }
    ignore((scores, weights))
    let fit : @surrogate.Fit = {
      coefficients: [0.1],
      intercept: 0.0,
      weighted_r2: 0.0,
    }
    fit
  })
  reg_invalid(() => {
    ignore(
      @base.explain_instance_with_data(
        data,
        labels,
        distances,
        0,
        2,
        feature_selection=@lime.FeatureSelection::AllFeatures,
        model_regressor=Some(malformed),
      ),
    )
  })
  let nonfinite = @base.ModelRegressor::new((design, scores, weights) => {
    guard !design.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty design")
    }
    ignore((scores, weights))
    let width = design[0].length()
    let fit : @surrogate.Fit = {
      coefficients: Array::make(width, 0.1),
      intercept: 0.0 / 0.0,
      weighted_r2: 0.0,
    }
    fit
  })
  reg_invalid(() => {
    ignore(
      @base.explain_instance_with_data(
        data,
        labels,
        distances,
        0,
        2,
        feature_selection=@lime.FeatureSelection::AllFeatures,
        model_regressor=Some(nonfinite),
      ),
    )
  })
  let failing = @base.ModelRegressor::new((design, _scores, _weights) => {
    guard !design.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty design")
    }
    raise @lime.LimeError::PredictionFailed("regressor failed")
  })
  let caught = try {
    ignore(
      @base.explain_instance_with_data(
        data,
        labels,
        distances,
        0,
        2,
        feature_selection=@lime.FeatureSelection::AllFeatures,
        model_regressor=Some(failing),
      ),
    )
    None
  } catch {
    @lime.LimeError::PredictionFailed(message) => Some(message)
    _ => None
  }
  assert_true(caught is Some("regressor failed"))
}
