///|
fn viz_invalid(run : () -> Unit raise @moonlime.LimeError) -> Unit raise {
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
fn viz_multi() -> @moonlime.MultiExplanation {
  let entry : @moonlime.LabelExplanation = {
    label: 1,
    features: [
      { index: 0, label: "alpha<1>", weight: 2.0, },
      { index: 1, label: "beta&2", weight: -1.0, },
    ],
    intercept: 0.5,
    local_score: 1.2,
    model_score: 1.0,
    weighted_r2: 0.9,
  }
  let result : @moonlime.MultiExplanation = {
    mode: @moonlime.Mode::Classification,
    class_names: ["neg", "pos"],
    predictions: [0.2, 0.8],
    explanations: [entry],
  }
  result
}

///|
test "multi explanation svg export" {
  let exp = viz_multi()
  let svg = exp.as_svg(label=1, width=480)
  assert_true(svg.contains("<svg"))
  assert_true(svg.contains("width=\"480\""))
  assert_true(svg.contains("alpha&lt;1&gt;"))
  assert_true(svg.contains("beta&amp;2"))
  assert_true(svg.contains("#2e7d32"))
  assert_true(svg.contains("#c62828"))
  assert_true(svg.contains("</svg>"))
  assert_true(svg.contains("Label 1: pos"))
  viz_invalid(() => ignore(exp.as_svg(label=7)))
  let regression_entry : @moonlime.LabelExplanation = {
    label: 0,
    features: [{ index: 0, label: "x", weight: 1.5, }],
    intercept: 0.0,
    local_score: 1.5,
    model_score: 1.5,
    weighted_r2: 1.0,
  }
  let regression : @moonlime.MultiExplanation = {
    mode: @moonlime.Mode::Regression,
    class_names: ["value"],
    predictions: [1.5],
    explanations: [regression_entry],
  }
  let reg_svg = regression.as_svg()
  assert_true(reg_svg.contains("Regression"))
  assert_true(reg_svg.contains("x"))
  let labeled_svg = regression_entry.as_svg(width=320, title="Custom title")
  assert_true(labeled_svg.contains("Custom title"))
  assert_true(labeled_svg.contains("width=\"320\""))
}

///|
test "simplified explanation export helpers" {
  let explanation : @moonlime.Explanation = {
    features: [
      { index: 0, label: "f0", weight: 1.5, },
      { index: 1, label: "f1", weight: -0.5, },
    ],
    intercept: 0.25,
    model_score: 1.5,
    local_score: 1.25,
    weighted_r2: 0.95,
  }
  assert_eq(explanation.as_list(), [("f0", 1.5), ("f1", -0.5)])
  let multi = explanation.to_multi(label=1, class_names=["neg", "pos"])
  assert_eq(multi.available_labels(), [1])
  assert_eq(multi.explanations[0].features.length(), 2)
  let json = explanation.to_json()
  assert_true(json.contains("\"model_score\":1.5"))
  assert_true(json.contains("\"weighted_r2\":0.95"))
  let svg = explanation.as_svg(width=400)
  assert_true(svg.contains("<svg"))
  assert_true(svg.contains("f0"))
  assert_true(svg.contains("f1"))
  let html = explanation.as_html()
  let saved = []
  explanation.save_to_file("result.html", (path, body) => {
    saved.push((path, body))
  })
  assert_eq(saved, [("result.html", html)])
  assert_true(html.contains("<!DOCTYPE html>"))
  assert_true(html.contains("f0"))
}
