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
test "chinese tokens explain the keyword with positive weight" {
  let tokens = ["我", "爱", "编程"]
  let predict = fn(
    rows : Array[String],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(text => if text.contains("编程") { 2.0 } else { 0.0 })
  }
  let config : @lime.Config = { samples: 1200, max_features: 5, seed: 11UL, }
  let exp = @text.explain(tokens, predict, separator="", config~)
  assert_close(exp.model_score, 2.0, 1.0e-12)
  assert_eq(exp.features.length(), 3)
  assert_eq(exp.features[0].index, 2)
  assert_eq(exp.features[0].label, "编程")
  assert_true(exp.features[0].weight > 0.5)
  assert_true(exp.local_score > 1.0)
  assert_true(exp.weighted_r2 > 0.5)
}

///|
test "repeated tokens stay separate by position" {
  let tokens = ["cat", "sat", "cat"]
  let predict = fn(
    rows : Array[String],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(text => {
      let mut count = 0
      for part in text.split(" ") {
        if part == "cat" {
          count += 1
        }
      }
      count.to_double() * 2.0
    })
  }
  let config : @lime.Config = { samples: 1500, max_features: 5, seed: 13UL, }
  let exp = @text.explain(tokens, predict, separator=" ", config~)
  assert_close(exp.model_score, 4.0, 1.0e-12)
  assert_eq(exp.features.length(), 3)
  let mut weight_zero = 0.0
  let mut weight_one = 0.0
  let mut weight_two = 0.0
  for feature in exp.features {
    if feature.index == 0 {
      weight_zero = feature.weight
    } else if feature.index == 1 {
      weight_one = feature.weight
    } else if feature.index == 2 {
      weight_two = feature.weight
    }
  }
  assert_true(weight_zero > 0.5)
  assert_true(weight_two > 0.5)
  assert_true(abs_double(weight_one) < abs_double(weight_zero))
}

///|
test "separator rebuilds the original text" {
  let tokens = ["a", "b", "c"]
  let predict = fn(
    rows : Array[String],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(text => if text == "a|b|c" { 1.0 } else { 0.0 })
  }
  let config : @lime.Config = { samples: 500, max_features: 5, seed: 2UL, }
  let exp = @text.explain(tokens, predict, separator="|", config~)
  assert_close(exp.model_score, 1.0, 1.0e-12)
  assert_eq(exp.features.length(), 3)
  let labels : Array[String] = []
  for feature in exp.features {
    labels.push(feature.label)
  }
  labels.sort()
  assert_eq(labels, ["a", "b", "c"])
  assert_true(exp.local_score > 0.5)
}

///|
test "empty perturbation predicts the empty string and is allowed" {
  let tokens = ["a", "b"]
  let seen_empty = [false]
  let predict = fn(
    rows : Array[String],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(text => {
      if text.is_empty() {
        seen_empty[0] = true
      }
      if text.contains("a") {
        1.0
      } else {
        0.0
      }
    })
  }
  let config : @lime.Config = { samples: 300, max_features: 2, seed: 1UL, }
  let exp = @text.explain(tokens, predict, separator="", config~)
  assert_true(seen_empty[0])
  assert_eq(exp.features.length(), 2)
  for feature in exp.features {
    assert_true(feature.weight.is_finite())
  }
}

///|
test "deleting the keyword lowers the predicted score" {
  let tokens = ["坏", "好"]
  let predict = fn(
    rows : Array[String],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(text => {
      if text.contains("坏") {
        3.0
      } else if text.contains("好") {
        1.0
      } else {
        0.0
      }
    })
  }
  let config : @lime.Config = { samples: 800, max_features: 5, seed: 17UL, }
  let exp = @text.explain(tokens, predict, separator="", config~)
  assert_close(exp.model_score, 3.0, 1.0e-12)
  assert_eq(exp.features[0].index, 0)
  assert_eq(exp.features[0].label, "坏")
  assert_true(exp.features[0].weight > 0.0)
  assert_true(exp.local_score > 1.5)
}

///|
test "same seed reproduces the text explanation" {
  let tokens = ["我", "爱", "编程"]
  let predict = fn(
    rows : Array[String],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(text => if text.contains("编程") { 2.0 } else { 0.0 })
  }
  let config : @lime.Config = { samples: 400, max_features: 3, seed: 9UL, }
  let first = @text.explain(tokens, predict, separator="", config~)
  let second = @text.explain(tokens, predict, separator="", config~)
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
test "text feature selection respects max_features" {
  let tokens = ["a", "b", "c", "d", "e", "f"]
  let predict = fn(
    rows : Array[String],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(text => text.length().to_double())
  }
  let config : @lime.Config = { samples: 400, max_features: 2, seed: 4UL, }
  let exp = @text.explain(tokens, predict, separator="", config~)
  assert_eq(exp.features.length(), 2)
  for i in 0..<exp.features.length() {
    assert_true(exp.features[i].index >= 0 && exp.features[i].index < 6)
    assert_true(exp.features[i].weight.is_finite())
    for j in (i + 1)..<exp.features.length() {
      assert_true(exp.features[i].index != exp.features[j].index)
    }
  }
}

///|
test "text explain does not mutate tokens" {
  let tokens = ["我", "爱", "编程"]
  let before = tokens.copy()
  let predict = fn(
    rows : Array[String],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    rows.map(text => if text.contains("编程") { 2.0 } else { 0.0 })
  }
  let config : @lime.Config = { samples: 50, max_features: 3, seed: 5UL, }
  ignore(@text.explain(tokens, predict, separator="", config~))
  assert_eq(tokens, before)
}

///|
test "text prediction failure is propagated" {
  let tokens = ["我", "爱", "编程"]
  let failing = fn(
    rows : Array[String],
  ) -> Array[Double] raise @lime.LimeError {
    let _ = rows
    raise @lime.PredictionFailed("boom")
  }
  let config : @lime.Config = { samples: 10, max_features: 2, seed: 3UL, }
  let caught = try {
    ignore(@text.explain(tokens, failing, separator="", config~))
    None
  } catch {
    @lime.PredictionFailed(message) => Some(message)
    _ => None
  }
  assert_true(caught is Some("boom"))
}

///|
test "invalid text inputs are rejected" {
  let predict = fn(
    rows : Array[String],
  ) -> Array[Double] raise @lime.LimeError {
    guard !rows.is_empty() else { raise @lime.InvalidInput("empty batch") }
    Array::make(rows.length(), 1.0)
  }
  expect_invalid(() => ignore(@text.explain([], predict)))
  expect_invalid(() => ignore(@text.explain([""], predict)))
  let bad_samples : @lime.Config = { samples: 1, max_features: 2, seed: 1UL, }
  expect_invalid(() => ignore(@text.explain(["a"], predict, config=bad_samples)))
  let bad_features : @lime.Config = { samples: 10, max_features: 0, seed: 1UL, }
  expect_invalid(() => {
    ignore(@text.explain(["a"], predict, config=bad_features))
  })
}
