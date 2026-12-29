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
fn linear_background() -> Array[Array[Double]] {
  [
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
}

///|
fn linear_model(
  rows : Array[Array[Double]],
) -> Array[Double] raise @lime.LimeError {
  guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
  rows.map(row => 1.0 + 5.0 * row[0] - 1.5 * row[1])
}

///|
test "known linear model ranks the dominant feature and keeps its sign" {
  let background = linear_background()
  let config : @lime.Config = { samples: 1500, max_features: 5, seed: 42UL, }
  let exp = @tabular.explain([0.8, 0.4], background, linear_model, config~)
  assert_close(exp.model_score, 4.4, 1.0e-12)
  assert_true(exp.features.length() >= 2)
  assert_eq(exp.features[0].index, 0)
  assert_true(exp.features[0].weight > 0.0)
  let mut weight_one = 0.0
  let mut found_one = false
  for feature in exp.features {
    if feature.index == 1 {
      weight_one = feature.weight
      found_one = true
    }
  }
  assert_true(found_one)
  assert_true(weight_one < 0.0)
  assert_true(abs_double(exp.features[0].weight) > abs_double(weight_one))
  assert_true(exp.local_score > 3.0 && exp.local_score < 5.5)
  assert_true(exp.weighted_r2 > 0.8)
}

///|
test "same seed reproduces the same explanation" {
  let background = linear_background()
  let config : @lime.Config = { samples: 600, max_features: 4, seed: 7UL, }
  let first = @tabular.explain([0.8, 0.4], background, linear_model, config~)
  let second = @tabular.explain([0.8, 0.4], background, linear_model, config~)
  assert_close(first.intercept, second.intercept, 0.0)
  assert_close(first.model_score, second.model_score, 0.0)
  assert_close(first.local_score, second.local_score, 0.0)
  assert_close(first.weighted_r2, second.weighted_r2, 0.0)
  assert_eq(first.features.length(), second.features.length())
  for i in 0..<first.features.length() {
    assert_eq(first.features[i].index, second.features[i].index)
    assert_eq(first.features[i].label, second.features[i].label)
    assert_close(first.features[i].weight, second.features[i].weight, 0.0)
  }
}

///|
test "constant background column is omitted from perturbations" {
  let background = [
    [0.0, 3.0],
    [1.0, 3.0],
    [2.0, 3.0],
    [3.0, 3.0],
    [4.0, 3.0],
    [5.0, 3.0],
  ]
  let predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(row => 2.0 * row[0] - 4.0 * row[1] + 3.0)
  }
  let config : @lime.Config = { samples: 600, max_features: 5, seed: 7UL, }
  let exp = @tabular.explain([2.5, 3.0], background, predict, config~)
  assert_eq(exp.features.length(), 1)
  assert_eq(exp.features[0].index, 0)
  assert_true(exp.features[0].weight > 0.0)
  assert_close(exp.model_score, 2.0 * 2.5 - 4.0 * 3.0 + 3.0, 1.0e-12)
  assert_close(exp.local_score, exp.model_score, 0.5)
}

///|
test "all constant background returns a constant explanation" {
  let background = [[2.0, 3.0], [2.0, 3.0], [2.0, 3.0]]
  let predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    Array::make(rows.length(), 7.0)
  }
  let config : @lime.Config = { samples: 20, max_features: 5, seed: 1UL, }
  let exp = @tabular.explain([2.0, 3.0], background, predict, config~)
  assert_true(exp.features.is_empty())
  assert_close(exp.intercept, 7.0, 1.0e-12)
  assert_close(exp.model_score, 7.0, 1.0e-12)
  assert_close(exp.local_score, 7.0, 1.0e-12)
  assert_close(exp.weighted_r2, 1.0, 1.0e-12)
}

///|
test "explain does not mutate sample or background" {
  let sample = [0.8, 0.4]
  let sample_before = sample.copy()
  let background = linear_background()
  let background_before = background.map(row => row.copy())
  let config : @lime.Config = { samples: 100, max_features: 2, seed: 3UL, }
  ignore(@tabular.explain(sample, background, linear_model, config~))
  assert_eq(sample, sample_before)
  assert_eq(background.length(), background_before.length())
  for i in 0..<background.length() {
    assert_eq(background[i], background_before[i])
  }
}

///|
test "prediction failure is propagated" {
  let background = linear_background()
  let failing = fn(
    rows : Array[Array[Double]],
  ) -> Array[Double] raise @lime.LimeError {
    let _ = rows
    raise @lime.PredictionFailed("boom")
  }
  let config : @lime.Config = { samples: 10, max_features: 2, seed: 3UL, }
  let caught = try {
    ignore(@tabular.explain([0.8, 0.4], background, failing, config~))
    None
  } catch {
    @lime.PredictionFailed(message) => Some(message)
    _ => None
  }
  assert_true(caught is Some("boom"))
}

///|
test "feature selection respects max_features" {
  let width = 6
  let background = Array::makei(24, i => {
    let row = Array::make(width, 0.0)
    for j in 0..<width {
      row[j] = (i * (j + 1) % 7).to_double() / 7.0
    }
    row
  })
  let predict = fn(
    rows : Array[Array[Double]],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(row => {
      let mut score = 0.0
      for j in 0..<width {
        score += (j.to_double() + 1.0) * row[j]
      }
      score
    })
  }
  let sample = Array::make(width, 0.5)
  let config : @lime.Config = { samples: 600, max_features: 3, seed: 5UL, }
  let exp = @tabular.explain(sample, background, predict, config~)
  assert_eq(exp.features.length(), 3)
  for i in 0..<exp.features.length() {
    assert_true(exp.features[i].index >= 0 && exp.features[i].index < width)
    assert_true(exp.features[i].weight.is_finite())
    for j in (i + 1)..<exp.features.length() {
      assert_true(exp.features[i].index != exp.features[j].index)
    }
  }
}

///|
test "invalid tabular inputs are rejected" {
  let background = linear_background()
  expect_invalid(() => ignore(@tabular.explain([], background, linear_model)))
  expect_invalid(() => ignore(@tabular.explain([1.0, 2.0], [], linear_model)))
  expect_invalid(() => ignore(@tabular.explain([1.0], background, linear_model)))
  expect_invalid(() => {
    ignore(@tabular.explain([1.0 / 0.0, 1.0], background, linear_model))
  })
  let bad_background = background.copy()
  bad_background[0] = [0.0 / 0.0, 0.0]
  expect_invalid(() => {
    ignore(@tabular.explain([1.0, 2.0], bad_background, linear_model))
  })
  let bad_samples : @lime.Config = { samples: 1, max_features: 2, seed: 1UL, }
  expect_invalid(() => {
    ignore(
      @tabular.explain([1.0, 2.0], background, linear_model, config=bad_samples),
    )
  })
  let bad_features : @lime.Config = { samples: 10, max_features: 0, seed: 1UL, }
  expect_invalid(() => {
    ignore(
      @tabular.explain(
        [1.0, 2.0],
        background,
        linear_model,
        config=bad_features,
      ),
    )
  })
}
