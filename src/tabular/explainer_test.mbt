///|
fn explainer_abs(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
fn explainer_close(
  actual : Double,
  expected : Double,
  tolerance : Double,
) -> Unit raise {
  assert_true(explainer_abs(actual - expected) <= tolerance)
}

///|
fn explainer_invalid(run : () -> Unit raise @lime.LimeError) -> Unit raise {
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
fn sigmoid(value : Double) -> Double {
  1.0 / (1.0 + @math.exp(-value))
}

///|
fn dense_training() -> Array[Array[Double]] {
  [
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
    [0.5, 1.5],
    [1.5, 0.5],
    [2.5, 1.5],
    [1.5, 2.5],
  ]
}

///|
fn logistic_rows(
  rows : Array[Array[Double]],
) -> Array[Array[Double]] raise @lime.LimeError {
  guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
  rows.map(row => {
    let probability = sigmoid(1.0 + 2.0 * row[0] - row[1])
    [1.0 - probability, probability]
  })
}

///|
test "dense tabular classification with quartile discretization" {
  let training = dense_training()
  let training_before = training.map(row => row.copy())
  let explainer = @tabular.LimeTabularExplainer::new(
    training,
    mode=@lime.Mode::Classification,
    feature_names=["x", "y"],
    class_names=["neg", "pos"],
    discretize_continuous=true,
    discretizer=@discretize.DiscretizerKind::Quartile,
    seed=42UL,
  )
  let captured : Array[Array[Array[Double]]] = []
  let data_row = [1.0, 1.0]
  let data_before = data_row.copy()
  let predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    captured.push(rows.map(row => row.copy()))
    logistic_rows(rows)
  }
  let exp = explainer.explain_instance(
    data_row,
    predict,
    labels=[1],
    num_features=2,
    num_samples=400,
  )
  let is_classification = match exp.mode {
    @lime.Mode::Classification => true
    @lime.Mode::Regression => false
  }
  assert_true(is_classification)
  assert_eq(exp.class_names, ["neg", "pos"])
  assert_eq(exp.predictions.length(), 2)
  explainer_close(exp.predictions[1], sigmoid(2.0), 1.0e-12)
  assert_eq(exp.available_labels(), [1])
  assert_eq(exp.explanations[0].label, 1)
  assert_eq(exp.explanations[0].features.length(), 2)
  let mut has_x = false
  let mut has_y = false
  for feature in exp.explanations[0].features {
    assert_true(feature.index == 0 || feature.index == 1)
    if feature.label.contains("x") {
      has_x = true
    }
    if feature.label.contains("y") {
      has_y = true
    }
    assert_true(feature.weight.is_finite())
  }
  assert_true(has_x && has_y)
  let entry = exp.explanations[0]
  explainer_close(
    entry.local_score,
    entry.intercept + entry.features[0].weight + entry.features[1].weight,
    1.0e-12,
  )
  explainer_close(entry.model_score, exp.predictions[1], 0.0)
  assert_true(entry.weighted_r2.is_finite())
  assert_eq(data_row, data_before)
  assert_eq(training.length(), training_before.length())
  for i in 0..<training.length() {
    assert_eq(training[i], training_before[i])
  }
  assert_eq(captured.length(), 1)
  let inverse = captured[0]
  assert_eq(inverse.length(), 400)
  assert_eq(inverse[0], [1.0, 1.0])
  for row in inverse {
    assert_true(row[0] >= 0.0 && row[0] <= 3.0)
    assert_true(row[1] >= 0.0 && row[1] <= 3.0)
  }
  let again = explainer.explain_instance(
    [1.0, 1.0],
    logistic_rows,
    labels=[1],
    num_features=2,
    num_samples=400,
  )
  explainer_close(again.explanations[0].intercept, entry.intercept, 0.0)
  for i in 0..<entry.features.length() {
    assert_eq(again.explanations[0].features[i].index, entry.features[i].index)
    explainer_close(
      again.explanations[0].features[i].weight,
      entry.features[i].weight,
      0.0,
    )
  }
}

///|
test "decile, entropy and supplied stats discretizers integrate" {
  let training : Array[Array[Double]] = []
  for i in 0..<10 {
    training.push([i.to_double()])
  }
  let decile = @tabular.LimeTabularExplainer::new(
    training,
    mode=@lime.Mode::Classification,
    feature_names=["x"],
    class_names=["neg", "pos"],
    discretizer=@discretize.DiscretizerKind::Decile,
    seed=5UL,
  )
  let predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(row => {
      let probability = sigmoid(row[0] - 4.0)
      [1.0 - probability, probability]
    })
  }
  let decile_exp = decile.explain_instance(
    [3.0],
    predict,
    labels=[1],
    num_features=1,
    num_samples=120,
  )
  assert_eq(decile_exp.explanations[0].features[0].label, "2.70 < x <= 3.60")
  let binary_labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
  let entropy = @tabular.LimeTabularExplainer::new(
    training,
    mode=@lime.Mode::Classification,
    training_labels=binary_labels,
    feature_names=["x"],
    class_names=["neg", "pos"],
    discretizer=@discretize.DiscretizerKind::Entropy,
    seed=5UL,
  )
  let entropy_exp = entropy.explain_instance(
    [2.0],
    predict,
    labels=[1],
    num_features=1,
    num_samples=120,
  )
  assert_eq(entropy_exp.explanations[0].features[0].label, "x <= 4.50")
  explainer_invalid(() => {
    ignore(
      @tabular.LimeTabularExplainer::new(
        training,
        mode=@lime.Mode::Classification,
        feature_names=["x"],
        discretizer=@discretize.DiscretizerKind::Entropy,
      ),
    )
  })
  let stats : @discretize.TrainingStats = {
    means: [[0.5, 3.5]],
    stds: [[0.2, 0.4]],
    mins: [[0.0, 2.0]],
    maxs: [[2.0, 4.0]],
    feature_values: [[0.0, 1.0]],
    feature_frequencies: [[0.5, 0.5]],
    bins: [[2.0]],
  }
  let stats_data = [[0.0], [1.0], [3.0], [4.0]]
  let stats_explainer = @tabular.LimeTabularExplainer::new(
    stats_data,
    mode=@lime.Mode::Classification,
    feature_names=["x"],
    class_names=["neg", "pos"],
    training_data_stats=Some(stats),
    seed=5UL,
  )
  let stats_capture : Array[Array[Array[Double]]] = []
  let stats_exp = stats_explainer.explain_instance(
    [1.0],
    rows => {
      stats_capture.push(rows.map(row => row.copy()))
      rows.map(row => {
        let probability = sigmoid(row[0] - 2.0)
        [1.0 - probability, probability]
      })
    },
    labels=[1],
    num_features=1,
    num_samples=80,
  )
  assert_eq(stats_exp.explanations[0].features[0].label, "x <= 2.00")
  assert_eq(stats_capture[0][0], [1.0])
  for row in stats_capture[0] {
    assert_true(row[0] >= 0.0 && row[0] <= 4.0)
  }
  let bad_stats : @discretize.TrainingStats = {
    means: [[0.5, 3.5]],
    stds: [[0.2, 0.4]],
    mins: [[0.0, 2.0]],
    maxs: [[2.0, 4.0]],
    feature_values: [[]],
    feature_frequencies: [[]],
    bins: [[2.0]],
  }
  explainer_invalid(() => {
    ignore(
      @tabular.LimeTabularExplainer::new(
        stats_data,
        mode=@lime.Mode::Classification,
        feature_names=["x"],
        class_names=["neg", "pos"],
        training_data_stats=Some(bad_stats),
      ),
    )
  })
}

///|
test "categorical features, sampling methods and distance metrics" {
  let training = [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.5],
    [1.0, 1.5],
    [2.0, 0.2],
    [2.0, 1.8],
    [0.0, 2.0],
    [1.0, 2.5],
    [2.0, 3.0],
    [0.0, 0.5],
  ]
  let category_names : Map[Int32, Array[String]] = {
    0: ["red", "green", "blue"],
  }
  let explainer = @tabular.LimeTabularExplainer::new(
    training,
    mode=@lime.Mode::Classification,
    feature_names=["cat", "x"],
    categorical_features=[0],
    categorical_names=category_names,
    class_names=["neg", "pos"],
    discretize_continuous=false,
    seed=99UL,
  )
  let captured : Array[Array[Array[Double]]] = []
  let predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    captured.push(rows.map(row => row.copy()))
    rows.map(row => {
      let probability = sigmoid(0.5 * row[0] + row[1])
      [1.0 - probability, probability]
    })
  }
  let data_row = [1.0, 1.0]
  let exp = explainer.explain_instance(
    data_row,
    predict,
    labels=[1],
    num_features=2,
    num_samples=300,
    sampling_method=@tabular.SamplingMethod::Gaussian,
  )
  explainer_close(exp.predictions[1], sigmoid(1.5), 1.0e-12)
  assert_eq(exp.explanations[0].features.length(), 2)
  let mut has_category = false
  let mut has_continuous = false
  for feature in exp.explanations[0].features {
    if feature.label == "cat=green" {
      has_category = true
    }
    if feature.label == "x" {
      has_continuous = true
    }
  }
  assert_true(has_category && has_continuous)
  let inverse = captured[0]
  assert_eq(inverse[0], [1.0, 1.0])
  for row in inverse {
    assert_true(row[0] == 0.0 || row[0] == 1.0 || row[0] == 2.0)
    assert_true(row[1].is_finite())
  }
  let lhs_first = explainer.explain_instance(
    data_row,
    predict,
    labels=[1],
    num_features=2,
    num_samples=200,
    sampling_method=@tabular.SamplingMethod::Lhs,
  )
  let lhs_second = explainer.explain_instance(
    data_row,
    predict,
    labels=[1],
    num_features=2,
    num_samples=200,
    sampling_method=@tabular.SamplingMethod::Lhs,
  )
  explainer_close(
    lhs_first.explanations[0].intercept,
    lhs_second.explanations[0].intercept,
    0.0,
  )
  for
    metric in [
      @tabular.DistanceMetric::Euclidean,
      @tabular.DistanceMetric::Manhattan,
      @tabular.DistanceMetric::Cosine,
    ] {
    let metric_exp = explainer.explain_instance(
      data_row,
      predict,
      labels=[1],
      num_features=2,
      num_samples=100,
      distance_metric=metric,
    )
    for feature in metric_exp.explanations[0].features {
      assert_true(feature.weight.is_finite())
    }
  }
  let discretized = @tabular.LimeTabularExplainer::new(
    training,
    mode=@lime.Mode::Classification,
    feature_names=["cat", "x"],
    categorical_features=[0],
    categorical_names=category_names,
    class_names=["neg", "pos"],
    discretize_continuous=true,
    discretizer=@discretize.DiscretizerKind::Quartile,
    seed=99UL,
  )
  let disc_exp = discretized.explain_instance(
    data_row,
    predict,
    labels=[1],
    num_features=2,
    num_samples=200,
  )
  let mut disc_has_category = false
  let mut disc_has_interval = false
  for feature in disc_exp.explanations[0].features {
    if feature.label == "cat=green" {
      disc_has_category = true
    }
    if (feature.label.contains("x") && feature.label.contains("<=")) ||
      feature.label.contains("x >") {
      disc_has_interval = true
    }
  }
  assert_true(disc_has_category)
  assert_true(disc_has_interval)
}

///|
test "regression, top labels and mode errors" {
  let training = dense_training()
  let regression = @tabular.LimeTabularExplainer::new(
    training,
    mode=@lime.Mode::Regression,
    feature_names=["x", "y"],
    discretize_continuous=false,
    seed=13UL,
  )
  let linear_predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(row => 3.0 * row[0] - 2.0 * row[1] + 1.0)
  }
  let exp = regression.explain_regression(
    [2.0, 0.5],
    linear_predict,
    num_features=2,
    num_samples=400,
  )
  let is_regression = match exp.mode {
    @lime.Mode::Regression => true
    @lime.Mode::Classification => false
  }
  assert_true(is_regression)
  assert_eq(exp.class_names, ["value"])
  explainer_close(exp.predictions[0], 6.0, 1.0e-12)
  assert_eq(exp.available_labels(), [0])
  assert_eq(exp.explanations[0].features.length(), 2)
  assert_eq(exp.explanations[0].features[0].index, 0)
  assert_true(exp.explanations[0].features[0].weight > 0.0)
  assert_eq(exp.explanations[0].features[1].index, 1)
  assert_true(exp.explanations[0].features[1].weight < 0.0)
  assert_true(exp.explanations[0].weighted_r2 > 0.9)
  explainer_invalid(() => {
    ignore(
      regression.explain_instance(
        [2.0, 0.5],
        logistic_rows,
        labels=[0],
        num_features=2,
        num_samples=50,
      ),
    )
  })
  let classification = @tabular.LimeTabularExplainer::new(
    training,
    mode=@lime.Mode::Classification,
    feature_names=["x", "y"],
    class_names=["neg", "pos"],
    discretize_continuous=false,
    seed=13UL,
  )
  explainer_invalid(() => {
    ignore(
      classification.explain_regression(
        [2.0, 0.5],
        linear_predict,
        num_features=2,
        num_samples=50,
      ),
    )
  })
  let top_explainer = @tabular.LimeTabularExplainer::new(
    training,
    mode=@lime.Mode::Classification,
    feature_names=["x", "y"],
    class_names=["a", "b", "c"],
    discretize_continuous=false,
    seed=17UL,
  )
  let constant_predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(_ => [0.1, 0.2, 0.7])
  }
  let top_exp = top_explainer.explain_instance(
    [1.0, 1.0],
    constant_predict,
    top_labels=2,
    num_features=2,
    num_samples=80,
  )
  assert_eq(top_exp.available_labels(), [2, 1])
  assert_eq(top_exp.class_names, ["a", "b", "c"])
  assert_eq(top_exp.predictions, [0.1, 0.2, 0.7])
}

///|
test "sparse training and sparse instance explanations" {
  let sparse_training : @tabular.SparseData = {
    width: 3,
    rows: [
      { indices: [0, 2], values: [1.0, 2.0], },
      { indices: [1], values: [1.0], },
      { indices: [0], values: [2.0], },
      { indices: [2], values: [1.5], },
      { indices: [0, 1, 2], values: [0.5, 1.0, 2.0], },
      { indices: [1, 2], values: [2.0, 1.0], },
    ],
  }
  let explainer = @tabular.LimeTabularExplainer::new_sparse(
    sparse_training,
    mode=@lime.Mode::Classification,
    feature_names=["a", "b", "c"],
    class_names=["neg", "pos"],
    seed=23UL,
  )
  let model = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(row => {
      let probability = sigmoid(row[0] - row[1] + 0.5 * row[2])
      [1.0 - probability, probability]
    })
  }
  let sparse_row : @tabular.SparseRow = { indices: [0, 2], values: [1.0, 2.0], }
  let exp = explainer.explain_instance_sparse(
    sparse_row,
    model,
    labels=[1],
    num_features=2,
    num_samples=200,
  )
  assert_eq(exp.available_labels(), [1])
  explainer_close(exp.predictions[1], sigmoid(1.0 + 0.0 + 1.0), 1.0e-12)
  assert_eq(exp.explanations[0].features.length(), 2)
  for feature in exp.explanations[0].features {
    assert_true(feature.index == 0 || feature.index == 2)
    assert_true(feature.label == "a" || feature.label == "c")
    assert_true(feature.weight.is_finite())
  }
  let empty_row : @tabular.SparseRow = { indices: [], values: [], }
  let empty_exp = explainer.explain_instance_sparse(
    empty_row,
    model,
    labels=[1],
    num_features=2,
    num_samples=50,
  )
  assert_true(empty_exp.explanations[0].features.is_empty())
  explainer_close(empty_exp.predictions[1], 0.5, 1.0e-12)
  let regression = @tabular.LimeTabularExplainer::new_sparse(
    sparse_training,
    mode=@lime.Mode::Regression,
    feature_names=["a", "b", "c"],
    seed=23UL,
  )
  let reg_predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(row => 3.0 * row[0] - 2.0 * row[2] + 1.0)
  }
  let reg_exp = regression.explain_regression_sparse(
    sparse_row,
    reg_predict,
    num_features=2,
    num_samples=150,
  )
  assert_eq(reg_exp.class_names, ["value"])
  explainer_close(reg_exp.predictions[0], 3.0 - 4.0 + 1.0, 1.0e-12)
  assert_eq(reg_exp.available_labels(), [0])
  explainer_invalid(() => {
    ignore(
      explainer.explain_regression_sparse(
        sparse_row,
        reg_predict,
        num_features=2,
        num_samples=50,
      ),
    )
  })
  let dense = @tabular.LimeTabularExplainer::new(
    [[0.0, 0.0], [1.0, 1.0]],
    mode=@lime.Mode::Classification,
    feature_names=["a", "b"],
    class_names=["neg", "pos"],
  )
  explainer_invalid(() => {
    ignore(
      dense.explain_instance_sparse(
        sparse_row,
        model,
        labels=[1],
        num_features=1,
        num_samples=50,
      ),
    )
  })
  explainer_invalid(() => {
    ignore(
      @tabular.LimeTabularExplainer::new_sparse(
        { width: 3, rows: [], },
        mode=@lime.Mode::Classification,
      ),
    )
  })
  explainer_invalid(() => {
    ignore(
      @tabular.LimeTabularExplainer::new_sparse(
        { width: 3, rows: [{ indices: [0, 0], values: [1.0, 2.0], }], },
        mode=@lime.Mode::Classification,
      ),
    )
  })
  explainer_invalid(() => {
    ignore(
      @tabular.LimeTabularExplainer::new_sparse(
        { width: 3, rows: [{ indices: [5], values: [1.0], }], },
        mode=@lime.Mode::Classification,
      ),
    )
  })
  explainer_invalid(() => {
    ignore(
      @tabular.LimeTabularExplainer::new_sparse(
        { width: 3, rows: [{ indices: [0], values: [0.0 / 0.0], }], },
        mode=@lime.Mode::Classification,
      ),
    )
  })
}

///|
test "recurrent tabular explainer flattens and reshapes batches" {
  let rec_training = [
    [[0.0], [1.0]],
    [[1.0], [0.0]],
    [[1.0], [1.0]],
    [[2.0], [1.0]],
    [[0.0], [2.0]],
    [[2.0], [2.0]],
  ]
  let explainer = @tabular.RecurrentTabularExplainer::new(
    rec_training,
    mode=@lime.Mode::Classification,
    class_names=["neg", "pos"],
    discretize_continuous=false,
    seed=21UL,
  )
  let classifier = fn(
    batch : Array[Array[Array[Double]]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !batch.is_empty() else { raise @lime.InvalidInput("empty batch") }
    batch.map(sample => {
      let score = 2.0 * sample[1][0] - sample[0][0]
      let probability = sigmoid(score)
      [1.0 - probability, probability]
    })
  }
  let data_row = [[0.5], [1.0]]
  let exp = explainer.explain_instance(
    data_row,
    classifier,
    labels=[1],
    num_features=2,
    num_samples=250,
  )
  explainer_close(exp.predictions[1], sigmoid(1.5), 1.0e-12)
  assert_eq(exp.explanations[0].features.length(), 2)
  let labels = exp.explanations[0].features.map(feature => feature.label)
  labels.sort()
  assert_eq(labels, ["feature_0_t-0", "feature_0_t-1"])
  let mut weight_early = 0.0
  let mut weight_late = 0.0
  for feature in exp.explanations[0].features {
    if feature.label == "feature_0_t-1" {
      weight_early = feature.weight
    } else if feature.label == "feature_0_t-0" {
      weight_late = feature.weight
    }
  }
  assert_true(weight_early < 0.0)
  assert_true(weight_late > 0.0)
  explainer_invalid(() => {
    ignore(
      explainer.explain_instance(
        [[0.5]],
        classifier,
        labels=[1],
        num_features=1,
        num_samples=50,
      ),
    )
  })
  explainer_invalid(() => {
    ignore(
      explainer.explain_instance(
        [[0.5, 1.0], [1.0, 2.0]],
        classifier,
        labels=[1],
        num_features=1,
        num_samples=50,
      ),
    )
  })
}

///|
test "supplied categorical stats without discretization" {
  let training = [[0.0], [1.0], [0.0], [1.0]]
  let stats : @discretize.TrainingStats = {
    means: [[]],
    stds: [[]],
    mins: [[]],
    maxs: [[]],
    feature_values: [[0.0, 1.0]],
    feature_frequencies: [[0.25, 0.75]],
    bins: [[]],
  }
  let name_map : Map[Int32, Array[String]] = { 0: ["no", "yes"] }
  let explainer = @tabular.LimeTabularExplainer::new(
    training,
    mode=@lime.Mode::Classification,
    feature_names=["cat"],
    categorical_features=[0],
    categorical_names=name_map,
    class_names=["neg", "pos"],
    discretize_continuous=false,
    training_data_stats=Some(stats),
    seed=31UL,
  )
  let captured : Array[Array[Array[Double]]] = []
  let predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    captured.push(rows.map(row => row.copy()))
    rows.map(row => {
      let probability = sigmoid(row[0] - 0.5)
      [1.0 - probability, probability]
    })
  }
  let exp = explainer.explain_instance(
    [1.0],
    predict,
    labels=[1],
    num_features=1,
    num_samples=120,
  )
  assert_eq(exp.explanations[0].features[0].label, "cat=yes")
  assert_eq(captured[0][0], [1.0])
  for row in captured[0] {
    assert_true(row[0] == 0.0 || row[0] == 1.0)
  }
  explainer_invalid(() => {
    ignore(
      @tabular.LimeTabularExplainer::new(
        [[0.5], [1.0]],
        mode=@lime.Mode::Classification,
        feature_names=["cat"],
        categorical_features=[0],
        discretize_continuous=false,
      ),
    )
  })
}

///|
test "custom regressor, sparse categorical and constant edge cases" {
  let dense_training = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
  let explainer = @tabular.LimeTabularExplainer::new(
    dense_training,
    mode=@lime.Mode::Classification,
    feature_names=["a", "b"],
    class_names=["neg", "pos"],
    feature_selection=@lime.FeatureSelection::AllFeatures,
    discretize_continuous=false,
    seed=3UL,
  )
  let dense_predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !rows.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    rows.map(row => {
      let probability = sigmoid(row[0] - row[1])
      [1.0 - probability, probability]
    })
  }
  let regressor = @base.ModelRegressor::new((design, scores, weights) => {
    guard !design.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty design")
    }
    ignore((scores, weights))
    let width = design[0].length()
    let fit : @surrogate.Fit = {
      coefficients: Array::make(width, 0.0),
      intercept: 7.0,
      weighted_r2: 0.5,
    }
    fit
  })
  let custom_exp = explainer.explain_instance(
    [1.0, 0.0],
    dense_predict,
    labels=[1],
    num_features=2,
    num_samples=40,
    model_regressor=Some(regressor),
  )
  explainer_close(custom_exp.explanations[0].intercept, 7.0, 1.0e-12)
  explainer_close(custom_exp.explanations[0].local_score, 7.0, 1.0e-12)
  explainer_close(custom_exp.explanations[0].weighted_r2, 0.5, 1.0e-12)
  assert_eq(custom_exp.explanations[0].features.length(), 2)
  let sparse_training : @tabular.SparseData = {
    width: 2,
    rows: [
      { indices: [0, 1], values: [1.0, 2.0], },
      { indices: [1], values: [1.0], },
      { indices: [0], values: [2.0], },
      { indices: [0, 1], values: [2.0, 3.0], },
      { indices: [1], values: [2.5], },
      { indices: [0], values: [1.0], },
    ],
  }
  let category_names : Map[Int32, Array[String]] = {
    0: ["red", "green", "blue"],
  }
  let sparse_explainer = @tabular.LimeTabularExplainer::new_sparse(
    sparse_training,
    mode=@lime.Mode::Classification,
    feature_names=["cat", "x"],
    categorical_features=[0],
    categorical_names=category_names,
    class_names=["neg", "pos"],
    seed=5UL,
  )
  let captured : Array[Array[Array[Double]]] = []
  let sparse_model = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !rows.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    captured.push(rows.map(row => row.copy()))
    rows.map(row => {
      let probability = sigmoid(0.5 * row[0] + 0.2 * row[1])
      [1.0 - probability, probability]
    })
  }
  let sparse_exp = sparse_explainer.explain_instance_sparse(
    { indices: [0, 1], values: [1.0, 2.0], },
    sparse_model,
    labels=[1],
    num_features=2,
    num_samples=150,
  )
  explainer_close(
    sparse_exp.predictions[1],
    sigmoid(0.5 * 1.0 + 0.2 * 2.0),
    1.0e-12,
  )
  let sparse_labels = sparse_exp.explanations[0].features.map(f => f.label)
  assert_true(sparse_labels.contains("cat=green"))
  assert_true(sparse_labels.contains("x"))
  assert_eq(captured[0][0], [1.0, 2.0])
  for row in captured[0] {
    assert_true(row[0] == 0.0 || row[0] == 1.0 || row[0] == 2.0)
  }
  let implicit_exp = sparse_explainer.explain_instance_sparse(
    { indices: [1], values: [1.5], },
    sparse_model,
    labels=[1],
    num_features=2,
    num_samples=80,
  )
  let implicit_labels = implicit_exp.explanations[0].features.map(f => f.label)
  assert_true(implicit_labels.contains("cat=red"))
  assert_true(implicit_labels.contains("x"))
  assert_eq(captured[1][0], [0.0, 1.5])
  let stats : @discretize.TrainingStats = {
    means: [[], []],
    stds: [[], []],
    mins: [[], []],
    maxs: [[], []],
    feature_values: [[0.0, 1.0, 2.0], []],
    feature_frequencies: [[0.2, 0.3, 0.5], []],
    bins: [[], []],
  }
  let stats_explainer = @tabular.LimeTabularExplainer::new_sparse(
    sparse_training,
    mode=@lime.Mode::Classification,
    feature_names=["cat", "x"],
    categorical_features=[0],
    categorical_names=category_names,
    class_names=["neg", "pos"],
    training_data_stats=Some(stats),
    seed=5UL,
  )
  let stats_exp = stats_explainer.explain_instance_sparse(
    { indices: [1], values: [1.0], },
    sparse_model,
    labels=[1],
    num_features=2,
    num_samples=60,
  )
  assert_true(
    stats_exp.explanations[0].features.map(f => f.label).contains("cat=red"),
  )
  let plain_sparse = @tabular.LimeTabularExplainer::new_sparse(
    sparse_training,
    mode=@lime.Mode::Classification,
    feature_names=["a", "b"],
    class_names=["neg", "pos"],
    seed=1UL,
  )
  let counter = [0]
  let varying = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !rows.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    rows.map(_ => {
      counter[0] += 1
      let probability = counter[0].to_double() / rows.length().to_double()
      [1.0 - probability, probability]
    })
  }
  let empty_exp = plain_sparse.explain_instance_sparse(
    { indices: [], values: [], },
    varying,
    labels=[1],
    num_features=1,
    num_samples=4,
  )
  assert_true(empty_exp.explanations[0].features.is_empty())
  explainer_close(empty_exp.explanations[0].intercept, 0.625, 1.0e-12)
  explainer_close(empty_exp.explanations[0].local_score, 0.625, 1.0e-12)
  explainer_close(empty_exp.explanations[0].model_score, 0.25, 1.0e-12)
  explainer_close(empty_exp.explanations[0].weighted_r2, 0.0, 1.0e-12)
}

///|
test "recurrent regression preserves time and feature axes" {
  let data = [
    [[0.0, 1.0], [2.0, 3.0]],
    [[2.0, 3.0], [4.0, 5.0]],
    [[3.0, 1.0], [0.0, 2.0]],
  ]
  let model = @tabular.RecurrentTabularExplainer::new(
    data,
    mode=@lime.Mode::Regression,
    discretize_continuous=false,
  )
  let exp = model.explain_regression(
    data[0],
    batch => batch.map(row => row[1][0] * 10.0 + row[0][1]),
    num_samples=100,
  )
  explainer_close(exp.predictions[0], 21.0, 1.0e-10)
}

///|
test "sparse batches preserve columns and match dense callback on identical samples" {
  let x : @tabular.SparseData = {
    width: 6,
    rows: [
      { indices: [5], values: [3.0], },
      { indices: [1, 5], values: [1.0, -1.0], },
      { indices: [], values: [], },
    ],
  }
  let e = @tabular.LimeTabularExplainer::new_sparse(
    x,
    categorical_features=[1],
    seed=3UL,
  )
  let score = fn(a, b) {
    let p = sigmoid(a + b)
    [1.0 - p, p]
  }
  let dense = e.explain_instance_sparse(
    x.rows[0],
    rows => rows.map(r => score(r[1], r[5])),
    num_samples=64,
  )
  let compact = e.explain_sparse_batch(
    x.rows[0],
    batch => {
      guard batch.width == 6 && batch.rows[0].indices == [5] else {
        raise @lime.InvalidInput("bad original")
      }
      batch.rows.map(row => {
        let vals = [0.0, 0.0]
        for k in 0..<row.indices.length() {
          vals[if row.indices[k] == 1 { 0 } else { 1 }] = row.values[k]
        }
        score(vals[0], vals[1])
      })
    },
    num_samples=64,
  )
  assert_eq(compact.to_json(), dense.to_json())
}

///|
test "wide sparse regression and empty row never require a full-width prediction batch" {
  let x : @tabular.SparseData = {
    width: 10000,
    rows: [{ indices: [9999], values: [4.0], }, { indices: [], values: [], }],
  }
  let e = @tabular.LimeTabularExplainer::new_sparse(x, mode=@lime.Regression)
  let predict = fn(
    batch : @tabular.SparseData,
  ) -> Array[Double] raise @lime.LimeError {
    guard batch.width == 10000 else {
      raise @lime.InvalidInput("missing width")
    }
    batch.rows.map(r => if r.values.is_empty() { 0.0 } else { r.values[0] })
  }
  let a = e.explain_sparse_batch_regression(x.rows[0], predict, num_samples=64)
  assert_eq(a.explanations[0].features[0].index, 9999)
  assert_eq(a.predictions[0], 4.0)
  let b = e.explain_sparse_batch_regression(x.rows[1], predict, num_samples=64)
  assert_eq(b.explanations[0].features.length(), 0)
  explainer_invalid(() => {
    ignore(e.explain_sparse_batch_regression(x.rows[0], _ => [], num_samples=3))
  })
}

///|
test "optional upstream CSR scale multiplies the uncentered row by training std" {
  let x : @tabular.SparseData = {
    width: 2,
    rows: [{ indices: [1], values: [4.0], }, { indices: [], values: [], }],
  }
  let explainer = @tabular.LimeTabularExplainer::new_sparse(
    x,
    upstream_sparse_scale=true,
    mode=@lime.Regression,
  )
  let first = []
  let regressor = @base.ModelRegressor::new((design, _, _) => {
    first.push(design[0][0])
    @surrogate.fit(
      design,
      Array::make(design.length(), 1.0),
      Array::make(design.length(), 1.0),
    )
  })
  ignore(
    explainer.explain_sparse_batch_regression(
      x.rows[0],
      batch => batch.rows.map(_ => 1.0),
      num_samples=8,
      model_regressor=Some(regressor),
    ),
  )
  assert_eq(first, [8.0])
}

///|
// Adapted from testFeatureNamesAndCategoricalFeats and testFeatureValues.
test "upstream default columns and empirical category frequencies" {
  let defaults = @tabular.LimeTabularExplainer::new([[0.0, 1.0], [1.0, 0.0]])
  assert_eq(defaults.feature_names, ["feature_0", "feature_1"])
  assert_eq(defaults.model_categorical_features, [0, 1])
  let e = @tabular.LimeTabularExplainer::new(
    [[0.0, 0.0, 2.0], [1.0, 1.0, 0.0], [0.0, 2.0, 2.0], [1.0, 3.0, 0.0]],
    categorical_features=[0, 1, 2],
  )
  assert_eq(e.feature_values, [[0.0, 1.0], [0.0, 1.0, 2.0, 3.0], [0.0, 2.0]])
  assert_eq(e.feature_frequencies, [
    [0.5, 0.5],
    [0.25, 0.25, 0.25, 0.25],
    [0.5, 0.5],
  ])
}
