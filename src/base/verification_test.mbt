///|
fn verify_abs(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
fn verify_close(
  actual : Double,
  expected : Double,
  tolerance : Double,
) -> Unit raise {
  assert_true(verify_abs(actual - expected) <= tolerance)
}

///|
fn verify_data() -> Array[Array[Double]] {
  [
    [1.0, 1.0, 1.0],
    [1.0, 1.0, -1.0],
    [1.0, -1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, 1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [-1.0, -1.0, -1.0],
  ]
}

///|
fn verify_labels() -> Array[Array[Double]] {
  let data = verify_data()
  data.map(row => {
    [
      -1.0 + 0.5 * row[0] + 1.5 * row[1] - 0.25 * row[2],
      1.0 + 2.0 * row[0] - 1.0 * row[1] + 0.5 * row[2],
    ]
  })
}

///|
fn verify_distances() -> Array[Double] {
  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}

///|
test "fixed neighborhood fixture verifies exact surrogate and ordering" {
  let data = verify_data()
  let labels = verify_labels()
  let distances = verify_distances()
  let all = @base.explain_instance_with_data(
    data,
    labels,
    distances,
    1,
    1,
    feature_names=["x0", "x1", "x2"],
    kernel=@base.Kernel::Gaussian(2.0),
    feature_selection=@lime.FeatureSelection::AllFeatures,
    alpha=0.0,
  )
  assert_eq(all.features.length(), 3)
  assert_eq(all.features[0].index, 0)
  assert_eq(all.features[0].label, "x0")
  verify_close(all.features[0].weight, 2.0, 1.0e-9)
  assert_eq(all.features[1].index, 1)
  verify_close(all.features[1].weight, -1.0, 1.0e-9)
  assert_eq(all.features[2].index, 2)
  verify_close(all.features[2].weight, 0.5, 1.0e-9)
  verify_close(all.intercept, 1.0, 1.0e-9)
  verify_close(all.local_score, 2.5, 1.0e-9)
  verify_close(all.model_score, 2.5, 1.0e-9)
  verify_close(all.weighted_r2, 1.0, 1.0e-9)
  let expected = @base.explain_instance_with_data(
    data,
    labels,
    distances,
    1,
    2,
    feature_names=["x0", "x1", "x2"],
    kernel=@base.Kernel::Gaussian(2.0),
    feature_selection=@lime.FeatureSelection::ForwardSelection,
    alpha=0.0,
  )
  for
    strategy in [
      @lime.FeatureSelection::ForwardSelection,
      @lime.FeatureSelection::HighestWeights,
      @lime.FeatureSelection::LassoPath,
      @lime.FeatureSelection::Auto,
    ] {
    let result = @base.explain_instance_with_data(
      data,
      labels,
      distances,
      1,
      2,
      feature_names=["x0", "x1", "x2"],
      kernel=@base.Kernel::Gaussian(2.0),
      feature_selection=strategy,
      alpha=0.0,
    )
    assert_eq(result.features.length(), 2)
    assert_eq(result.features[0].index, 0)
    verify_close(result.features[0].weight, 2.0, 1.0e-9)
    assert_eq(result.features[1].index, 1)
    verify_close(result.features[1].weight, -1.0, 1.0e-9)
    verify_close(result.intercept, 1.0, 1.0e-9)
    verify_close(result.model_score, 2.5, 1.0e-9)
    verify_close(result.local_score, 2.0, 1.0e-9)
    verify_close(result.weighted_r2, 40.0 / 42.0, 1.0e-9)
    assert_eq(result.features[0].label, expected.features[0].label)
  }
}

///|
test "fixed fixture verifies alpha ridge shrinkage values" {
  let data = verify_data()
  let labels = verify_labels()
  let distances = verify_distances()
  let result = @base.explain_instance_with_data(
    data,
    labels,
    distances,
    1,
    3,
    feature_names=["x0", "x1", "x2"],
    kernel=@base.Kernel::Gaussian(1.5),
    feature_selection=@lime.FeatureSelection::AllFeatures,
    alpha=1.0,
  )
  assert_eq(result.features.length(), 3)
  // Exact linear model with equal column norms: coefficients shrink by
  // 8 / (8 + alpha) = 8/9 when alpha = 1, unchanged intercept.
  verify_close(result.features[0].weight, 16.0 / 9.0, 1.0e-9)
  verify_close(result.features[1].weight, -8.0 / 9.0, 1.0e-9)
  verify_close(result.features[2].weight, 4.0 / 9.0, 1.0e-9)
  verify_close(result.intercept, 1.0, 1.0e-9)
  verify_close(result.local_score, 7.0 / 3.0, 1.0e-9)
  verify_close(result.model_score, 2.5, 1.0e-9)
  verify_close(result.weighted_r2, 80.0 / 81.0, 1.0e-9)
}

///|
test "fixed fixture verifies multi-label and regression outputs" {
  let data = verify_data()
  let labels = verify_labels()
  let distances = verify_distances()
  let multi = @base.explain_labels(
    data,
    labels,
    distances,
    [0, 1],
    3,
    mode=@lime.Mode::Classification,
    class_names=["first", "second"],
    feature_names=["x0", "x1", "x2"],
    kernel=@base.Kernel::Gaussian(2.0),
    feature_selection=@lime.FeatureSelection::AllFeatures,
    alpha=0.0,
  )
  assert_eq(multi.predictions, [0.75, 2.5])
  assert_eq(multi.available_labels(), [0, 1])
  let first = multi.explanation_for(0)
  assert_true(first is Some(_))
  match first {
    Some(entry) => {
      verify_close(entry.intercept, -1.0, 1.0e-9)
      verify_close(entry.features[0].weight, 1.5, 1.0e-9)
      verify_close(entry.features[1].weight, 0.5, 1.0e-9)
      verify_close(entry.features[2].weight, -0.25, 1.0e-9)
      verify_close(entry.local_score, 0.75, 1.0e-9)
      verify_close(entry.model_score, 0.75, 1.0e-9)
      verify_close(entry.weighted_r2, 1.0, 1.0e-9)
    }
    None => fail("missing first label")
  }
  let second = multi.explanation_for(1)
  match second {
    Some(entry) => {
      verify_close(entry.intercept, 1.0, 1.0e-9)
      verify_close(entry.features[0].weight, 2.0, 1.0e-9)
      verify_close(entry.features[1].weight, -1.0, 1.0e-9)
      verify_close(entry.features[2].weight, 0.5, 1.0e-9)
      verify_close(entry.local_score, 2.5, 1.0e-9)
      verify_close(entry.model_score, 2.5, 1.0e-9)
    }
    None => fail("missing second label")
  }
  let regression_labels = labels.map(row => [row[1]])
  let regression = @base.explain_regression(
    data,
    regression_labels,
    distances,
    3,
    feature_names=["x0", "x1", "x2"],
    kernel=@base.Kernel::Gaussian(2.0),
    feature_selection=@lime.FeatureSelection::AllFeatures,
    alpha=0.0,
  )
  assert_eq(regression.class_names, ["value"])
  assert_eq(regression.predictions, [2.5])
  verify_close(regression.explanations[0].local_score, 2.5, 1.0e-9)
  let json = multi.to_json()
  assert_true(json.contains("\"label\":0"))
  assert_true(json.contains("\"label\":1"))
  let map = multi.as_map()
  assert_eq(map[1][0].0, 0)
  verify_close(map[1][0].1, 2.0, 1.0e-9)
}

///|
// Upstream LimeBase uses weighted Ridge(alpha=1) with unpenalized intercept.
// xbar=3/4, centered weighted sum of squares=11/8, shrinkage=11/19.
test "unequal sample weights and default Ridge match closed form" {
  let result = @base.explain_instance_with_data(
    [[0.0], [1.0], [2.0]],
    [[1.0], [3.0], [5.0]],
    [0.0, 1.0, 2.0],
    0,
    1,
    kernel=@base.Kernel::Custom(d => if d == 0.0 { 1.0 } else { 0.5 }),
    feature_selection=@lime.FeatureSelection::AllFeatures,
  )
  verify_close(result.features[0].weight, 22.0 / 19.0, 1.0e-9)
  verify_close(result.intercept, 31.0 / 19.0, 1.0e-9)
  verify_close(result.local_score, 31.0 / 19.0, 1.0e-9)
  verify_close(result.weighted_r2, 297.0 / 361.0, 1.0e-9)
}
