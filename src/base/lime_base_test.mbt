///|
fn abs_double(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
fn assert_close(
  actual : Double,
  expected : Double,
  tolerance : Double,
) -> Unit raise {
  assert_true(abs_double(actual - expected) <= tolerance)
}

///|
fn expect_invalid(run : () -> Unit raise @lime.LimeError) -> Unit raise {
  let rejected = try {
    run()
    false
  } catch {
    @lime.InvalidInput(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
fn linear_data() -> Array[Array[Double]] {
  [
    [1.0, 1.0, 1.0],
    [0.0, 0.0, 0.0],
    [2.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [2.0, 0.0, 1.0],
    [0.0, 2.0, 1.0],
    [1.0, 2.0, 1.0],
    [2.0, 2.0, 0.0],
    [0.5, 1.5, 0.5],
  ]
}

///|
fn linear_labels(data : Array[Array[Double]]) -> Array[Array[Double]] {
  data.map(row => [2.0 * row[0] - 1.0 * row[1] + 0.05 * row[2]])
}

///|
fn linear_distances() -> Array[Double] {
  [0.0, 0.4, 0.6, 0.8, 0.5, 0.9, 1.1, 1.3, 0.7, 1.0]
}

///|
test "kernel variants and validation" {
  let gaussian = @base.Kernel::Gaussian(2.0)
  assert_close(gaussian.weight(0.0), 1.0, 1.0e-12)
  assert_close(gaussian.weight(2.0), 0.36787944117144233, 1.0e-12)
  let exponential = @base.Kernel::Exponential(2.0)
  assert_close(exponential.weight(2.0), 0.36787944117144233, 1.0e-12)
  let sqrt_gaussian = @base.Kernel::SqrtGaussian(2.0)
  assert_close(sqrt_gaussian.weight(2.0), 0.6065306597126334, 1.0e-12)
  let custom = @base.Kernel::Custom(distance => 1.0 / (1.0 + distance))
  assert_close(custom.weight(1.0), 0.5, 1.0e-12)
  expect_invalid(() => ignore(@base.Kernel::Gaussian(0.0).weight(0.0)))
  expect_invalid(() => ignore(@base.Kernel::Gaussian(-1.0).weight(0.0)))
  expect_invalid(() => ignore(@base.Kernel::Gaussian(0.0 / 0.0).weight(0.0)))
  expect_invalid(() => ignore(@base.Kernel::Exponential(1.0 / 0.0).weight(0.0)))
  expect_invalid(() => ignore(gaussian.weight(-1.0)))
  expect_invalid(() => ignore(gaussian.weight(0.0 / 0.0)))
  expect_invalid(() => ignore(@base.Kernel::Custom(_ => -1.0).weight(0.0)))
  expect_invalid(() => ignore(@base.Kernel::Custom(_ => 0.0 / 0.0).weight(0.0)))
}

///|
test "highest weights ranks by coefficient times original feature value" {
  let data = [
    [0.0, 1.0],
    [1.0, 1.0],
    [2.0, 1.0],
    [1.0, 2.0],
    [2.0, 2.0],
    [0.0, 2.0],
    [0.5, 1.5],
    [1.5, 0.5],
  ]
  let labels = data.map(row => [10.0 * row[0] + row[1]])
  let distances = [0.0, 0.5, 1.0, 0.6, 1.2, 1.5, 0.8, 1.0]
  let explanation = @base.explain_instance_with_data(
    data,
    labels,
    distances,
    0,
    1,
    feature_names=["high_slope_zero_here", "moderate"],
    kernel=@base.Kernel::Gaussian(5.0),
    feature_selection=@lime.FeatureSelection::HighestWeights,
  )
  assert_eq(explanation.features.length(), 1)
  assert_eq(explanation.features[0].index, 1)
  assert_eq(explanation.features[0].label, "moderate")
}

///|
test "forward selection finds the relevant features and sorted weights" {
  let data = linear_data()
  let labels = linear_labels(data)
  let explanation = @base.explain_instance_with_data(
    data,
    labels,
    linear_distances(),
    0,
    2,
    feature_names=["a", "b", "c"],
    kernel=@base.Kernel::Gaussian(2.0),
    feature_selection=@lime.FeatureSelection::ForwardSelection,
  )
  assert_eq(explanation.features.length(), 2)
  assert_eq(explanation.features[0].index, 0)
  assert_eq(explanation.features[0].label, "a")
  assert_true(explanation.features[0].weight > 0.0)
  assert_eq(explanation.features[1].index, 1)
  assert_eq(explanation.features[1].label, "b")
  assert_true(explanation.features[1].weight < 0.0)
  assert_true(
    abs_double(explanation.features[0].weight) >
    abs_double(explanation.features[1].weight),
  )
  let mut manual_score = explanation.intercept
  for feature in explanation.features {
    manual_score += data[0][feature.index] * feature.weight
  }
  assert_close(explanation.local_score, manual_score, 1.0e-12)
  assert_close(explanation.model_score, labels[0][0], 1.0e-12)
  assert_true(explanation.weighted_r2 > 0.95)
}

///|
test "all features ignores the requested limit" {
  let data = linear_data()
  let labels = linear_labels(data)
  let explanation = @base.explain_instance_with_data(
    data,
    labels,
    linear_distances(),
    0,
    1,
    kernel=@base.Kernel::Gaussian(2.0),
    feature_selection=@lime.FeatureSelection::AllFeatures,
  )
  assert_eq(explanation.features.length(), 3)
  assert_eq(explanation.features[0].index, 0)
  assert_eq(explanation.features[1].index, 1)
  assert_eq(explanation.features[2].index, 2)
}

///|
test "auto uses forward selection for few features" {
  let data = linear_data()
  let labels = linear_labels(data)
  let explanation = @base.explain_instance_with_data(
    data,
    labels,
    linear_distances(),
    0,
    2,
    kernel=@base.Kernel::Gaussian(2.0),
    feature_selection=@lime.FeatureSelection::Auto,
  )
  assert_eq(explanation.features.length(), 2)
  assert_eq(explanation.features[0].index, 0)
  assert_eq(explanation.features[1].index, 1)
}

///|
test "lasso path selects the relevant feature subset" {
  let data = linear_data()
  let labels = linear_labels(data)
  let explanation = @base.explain_instance_with_data(
    data,
    labels,
    linear_distances(),
    0,
    2,
    kernel=@base.Kernel::Gaussian(2.0),
    feature_selection=@lime.FeatureSelection::LassoPath,
  )
  assert_eq(explanation.features.length(), 2)
  let indices = explanation.features.map(feature => feature.index)
  let mut has_zero = false
  let mut has_one = false
  for index in indices {
    if index == 0 {
      has_zero = true
    }
    if index == 1 {
      has_one = true
    }
  }
  assert_true(has_zero && has_one)
}

///|
test "multi label classification explanations and exports" {
  let data = [
    [1.0, 0.0],
    [0.0, 0.0],
    [1.0, 1.0],
    [0.0, 1.0],
    [2.0, 0.0],
    [0.0, 2.0],
  ]
  let labels = data.map(row => {
    [-2.0 * row[0] + 1.0, row[0] - row[1], row[1] + 0.5]
  })
  let distances = [0.0, 0.5, 1.0, 1.0, 1.5, 1.5]
  let exp = @base.explain_labels(
    data,
    labels,
    distances,
    [0, 2],
    2,
    mode=@lime.Mode::Classification,
    class_names=["neg", "mid", "pos"],
    feature_names=["alpha", "beta"],
    kernel=@base.Kernel::Gaussian(5.0),
    feature_selection=@lime.FeatureSelection::ForwardSelection,
  )
  let is_classification = match exp.mode {
    @lime.Mode::Classification => true
    @lime.Mode::Regression => false
  }
  assert_true(is_classification)
  assert_eq(exp.class_names, ["neg", "mid", "pos"])
  assert_eq(exp.predictions, [-1.0, 1.0, 0.5])
  assert_eq(exp.available_labels(), [0, 2])
  assert_eq(exp.explanations.length(), 2)
  assert_eq(exp.explanations[0].label, 0)
  assert_eq(exp.explanations[0].features[0].index, 0)
  assert_eq(exp.explanations[0].features[0].label, "alpha")
  assert_true(exp.explanations[0].features[0].weight < 0.0)
  assert_eq(exp.explanations[1].label, 2)
  assert_eq(exp.explanations[1].features[0].index, 1)
  assert_eq(exp.explanations[1].features[0].label, "beta")
  assert_true(exp.explanations[1].features[0].weight > 0.0)
  assert_eq(exp.as_list(label=0)[0].0, "alpha")
  expect_invalid(() => ignore(exp.as_list()))
  let map = exp.as_map()
  assert_true(map.contains(0))
  assert_true(map.contains(2))
  assert_true(!map.contains(1))
  let mapped = exp.map_features((index, label) => (index + 10, "F:\{label}"))
  assert_eq(mapped.as_list(label=0)[0].0, "F:alpha")
  assert_eq(mapped.as_map()[0][0].0, 10)
  let json = exp.to_json()
  assert_true(json.contains("\"mode\":\"classification\""))
  assert_true(json.contains("\"class_names\":[\"neg\",\"mid\",\"pos\"]"))
  assert_true(json.contains("\"features\""))
  let html = exp.as_html()
  assert_true(html.contains("Label 0: neg"))
  assert_true(html.contains("Label 2: pos"))
  let only_two = exp.as_html(labels=[2])
  assert_true(only_two.contains("Label 2: pos"))
  assert_true(!only_two.contains("Label 0: neg"))
  expect_invalid(() => ignore(exp.as_html(labels=[1])))
}

///|
test "regression explanation output and exports" {
  let data = [
    [1.0, 0.0],
    [0.0, 0.0],
    [1.0, 1.0],
    [0.0, 1.0],
    [2.0, 0.0],
    [0.0, 2.0],
  ]
  let labels = data.map(row => [3.0 * row[0] - 2.0 * row[1] + 1.0])
  let distances = [0.0, 0.5, 1.0, 1.0, 1.5, 1.5]
  let exp = @base.explain_regression(
    data,
    labels,
    distances,
    2,
    feature_names=["f0", "f1"],
    kernel=@base.Kernel::Gaussian(5.0),
    feature_selection=@lime.FeatureSelection::ForwardSelection,
  )
  let is_regression = match exp.mode {
    @lime.Mode::Regression => true
    @lime.Mode::Classification => false
  }
  assert_true(is_regression)
  assert_eq(exp.class_names, ["value"])
  assert_eq(exp.predictions, [4.0])
  assert_eq(exp.available_labels(), [0])
  assert_eq(exp.explanations[0].label, 0)
  assert_eq(exp.explanations[0].features[0].index, 0)
  assert_true(exp.explanations[0].features[0].weight > 0.0)
  assert_eq(exp.explanations[0].features[1].index, 1)
  assert_true(exp.explanations[0].features[1].weight < 0.0)
  assert_eq(exp.as_list(), exp.as_list(label=99))
  let json = exp.to_json()
  assert_true(json.contains("\"mode\":\"regression\""))
  let html = exp.as_html()
  assert_true(html.contains("Mode: regression"))
  assert_true(html.contains("Label 0: value"))
}

///|
test "shared validation errors are rejected" {
  let data = linear_data()
  let labels = linear_labels(data)
  let distances = linear_distances()
  expect_invalid(() => {
    ignore(@base.explain_instance_with_data([], labels, distances, 0, 2))
  })
  let short_labels : Array[Array[Double]] = []
  for i in 0..<9 {
    short_labels.push(labels[i])
  }
  expect_invalid(() => {
    ignore(
      @base.explain_instance_with_data(data, short_labels, distances, 0, 2),
    )
  })
  let short_distances : Array[Double] = []
  for i in 0..<9 {
    short_distances.push(distances[i])
  }
  expect_invalid(() => {
    ignore(
      @base.explain_instance_with_data(data, labels, short_distances, 0, 2),
    )
  })
  let bad_distances = distances.copy()
  bad_distances[1] = -1.0
  expect_invalid(() => {
    ignore(@base.explain_instance_with_data(data, labels, bad_distances, 0, 2))
  })
  let bad_data = data.copy()
  bad_data[1] = [0.0 / 0.0, 0.0, 0.0]
  expect_invalid(() => {
    ignore(@base.explain_instance_with_data(bad_data, labels, distances, 0, 2))
  })
  expect_invalid(() => {
    ignore(@base.explain_instance_with_data(data, labels, distances, 0, 0))
  })
  expect_invalid(() => {
    ignore(
      @base.explain_instance_with_data(data, labels, distances, 0, 2, feature_names=[
        "a",
      ]),
    )
  })
  expect_invalid(() => {
    ignore(@base.explain_instance_with_data(data, labels, distances, 3, 2))
  })
  expect_invalid(() => {
    ignore(
      @base.explain_instance_with_data(
        data,
        labels,
        distances,
        0,
        2,
        alpha=-1.0,
      ),
    )
  })
  expect_invalid(() => {
    ignore(
      @base.explain_instance_with_data(
        data,
        labels,
        distances,
        0,
        2,
        kernel=@base.Kernel::Gaussian(0.0),
      ),
    )
  })
  expect_invalid(() => {
    ignore(
      @base.explain_instance_with_data(
        data,
        labels,
        distances,
        0,
        2,
        kernel=@base.Kernel::Custom(_ => 0.0),
      ),
    )
  })
  expect_invalid(() => {
    ignore(
      @base.explain_instance_with_data(
        data,
        labels,
        distances,
        0,
        2,
        kernel=@base.Kernel::Custom(_ => -1.0),
      ),
    )
  })
}

///|
test "multi label validation errors are rejected" {
  let data = [[1.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
  let labels = data.map(row => [row[0], row[1]])
  let distances = [0.0, 0.5, 1.0, 1.0]
  expect_invalid(() => {
    ignore(@base.explain_labels(data, labels, distances, [], 2))
  })
  expect_invalid(() => {
    ignore(@base.explain_labels(data, labels, distances, [2], 2))
  })
  expect_invalid(() => {
    ignore(
      @base.explain_labels(data, labels, distances, [0], 2, class_names=["only"]),
    )
  })
  expect_invalid(() => {
    ignore(
      @base.explain_labels(
        data,
        labels,
        distances,
        [0, 1],
        2,
        mode=@lime.Mode::Regression,
      ),
    )
  })
  let single = data.map(row => [row[0] + row[1]])
  expect_invalid(() => {
    ignore(
      @base.explain_labels(
        data,
        single,
        distances,
        [0, 0],
        2,
        mode=@lime.Mode::Regression,
      ),
    )
  })
  expect_invalid(() => {
    ignore(
      @base.explain_labels(
        data,
        single,
        distances,
        [0],
        2,
        mode=@lime.Mode::Regression,
        class_names=["a", "b"],
      ),
    )
  })
}

///|
test "standalone feature selection uses supplied kernel weights" {
  let x = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
  let y = [0.0, 2.0, 0.0, 2.0]
  let w = [1.0, 1.0, 1.0, 1.0]
  assert_eq(@base.feature_selection(x, y, w, 1), [1])
  let rejected = try {
    ignore(@base.feature_selection(x, y, [0.0, 0.0, 0.0, 0.0], 1))
    false
  } catch {
    @lime.InvalidInput(_) => true
    _ => false
  }
  assert_true(rejected)
}
