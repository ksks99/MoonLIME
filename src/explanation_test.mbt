///|
fn expect_invalid(run : () -> Unit raise @moonlime.LimeError) -> Unit raise {
  let rejected = try {
    run()
    false
  } catch {
    @moonlime.InvalidInput(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
fn sample_multi() -> @moonlime.MultiExplanation {
  let entry_one : @moonlime.LabelExplanation = {
    label: 1,
    features: [
      { index: 0, label: "alpha", weight: 2.0, },
      { index: 1, label: "beta", weight: -1.0, },
    ],
    intercept: 0.5,
    local_score: 1.2,
    model_score: 1.0,
    weighted_r2: 0.9,
  }
  let entry_zero : @moonlime.LabelExplanation = {
    label: 0,
    features: [{ index: 1, label: "beta", weight: 0.25, }],
    intercept: -0.5,
    local_score: -0.1,
    model_score: 0.2,
    weighted_r2: 0.4,
  }
  let result : @moonlime.MultiExplanation = {
    mode: @moonlime.Mode::Classification,
    class_names: ["neg", "pos"],
    predictions: [0.2, 0.8],
    explanations: [entry_one, entry_zero],
  }
  result
}

///|
test "multi explanation lists and lookup" {
  let exp = sample_multi()
  assert_eq(exp.available_labels(), [1, 0])
  assert_true(exp.explanation_for(0) is Some(_))
  assert_true(exp.explanation_for(2) is None)
  assert_eq(exp.as_list(), [("alpha", 2.0), ("beta", -1.0)])
  assert_eq(exp.as_list(label=0), [("beta", 0.25)])
  expect_invalid(() => ignore(exp.as_list(label=2)))
  let map = exp.as_map()
  assert_eq(map[1], [(0, 2.0), (1, -1.0)])
  assert_eq(map[0], [(1, 0.25)])
}

///|
test "regression list ignores label and uses single explanation" {
  let entry : @moonlime.LabelExplanation = {
    label: 0,
    features: [{ index: 0, label: "x", weight: 1.5, }],
    intercept: 0.0,
    local_score: 1.5,
    model_score: 1.5,
    weighted_r2: 1.0,
  }
  let exp : @moonlime.MultiExplanation = {
    mode: @moonlime.Mode::Regression,
    class_names: ["value"],
    predictions: [1.5],
    explanations: [entry],
  }
  assert_eq(exp.as_list(), [("x", 1.5)])
  assert_eq(exp.as_list(label=99), [("x", 1.5)])
}

///|
test "mapping features preserves weights and order" {
  let mapped = sample_multi().map_features((index, label) => {
    (index + 10, "mapped:\{label}")
  })
  assert_eq(mapped.explanations[0].label, 1)
  assert_eq(mapped.explanations[0].features[0].index, 10)
  assert_eq(mapped.explanations[0].features[0].label, "mapped:alpha")
  assert_eq(mapped.explanations[0].features[0].weight, 2.0)
  assert_eq(mapped.explanations[0].features[1].index, 11)
  assert_eq(mapped.explanations[0].features[1].label, "mapped:beta")
  assert_eq(mapped.as_list(label=0), [("mapped:beta", 0.25)])
}

///|
test "json and html export" {
  let entry : @moonlime.LabelExplanation = {
    label: 1,
    features: [
      { index: 0, label: "a\"b", weight: 2.0, },
      { index: 1, label: "<tag>", weight: -0.5, },
    ],
    intercept: 0.1,
    local_score: 0.8,
    model_score: 0.9,
    weighted_r2: 0.75,
  }
  let exp : @moonlime.MultiExplanation = {
    mode: @moonlime.Mode::Classification,
    class_names: ["<neg>", "pos&more"],
    predictions: [0.25, 0.75],
    explanations: [entry],
  }
  let json = exp.to_json()
  assert_true(json.contains("\"mode\":\"classification\""))
  assert_true(json.contains("\"class_names\":[\"<neg>\",\"pos&more\"]"))
  assert_true(json.contains("\"predictions\":[0.25,0.75]"))
  assert_true(json.contains("a\\\"b"))
  assert_true(json.contains("\"weight\":-0.5"))
  let html = exp.as_html()
  assert_true(html.contains("<!DOCTYPE html>"))
  assert_true(html.contains("&lt;tag&gt;"))
  assert_true(html.contains("&lt;neg&gt;"))
  assert_true(html.contains("pos&amp;more"))
  assert_true(html.contains("Label 1: pos&amp;more"))
  let filtered = exp.as_html(labels=[1])
  assert_true(filtered.contains("Label 1"))
  expect_invalid(() => ignore(exp.as_html(labels=[0])))
}

///|
test "HTML writer sends selected labels and propagates I/O errors" {
  let exp = sample_multi()
  let files : Map[String, String] = Map([])
  exp.save_to_file("demo.html", (path, body) => files[path] = body, labels=[1])
  let html = files["demo.html"]
  assert_true(html.contains("<details open><summary>"))
  assert_true(html.contains("</summary>"))
  assert_true(html.contains("<svg "))
  assert_false(html.contains("Label 0:"))
  assert_false(html.contains("<script"))
  let failed = try {
    exp.save_to_file("fail.html", (_, _) => {
      raise @moonlime.InvalidInput("read only")
    })
    false
  } catch {
    @moonlime.InvalidInput("read only") => true
    _ => false
  }
  assert_true(failed)
}

///|
test "HTML output panel respects mode-specific LIME flags" {
  let e = sample_multi()
  assert_false(e.as_html(predict_proba=false).contains("Model output"))
  assert_true(e.as_html(show_predicted_value=false).contains("Model output"))
  let regression : @moonlime.MultiExplanation = {
    ..e,
    mode: @moonlime.Regression,
    predictions: [1.0],
  }
  assert_false(
    regression.as_html(show_predicted_value=false).contains("Model output"),
  )
  assert_true(regression.as_html(predict_proba=false).contains("Model output"))
}
