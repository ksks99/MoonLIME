///|
fn pick_invalid(run : () -> Unit raise @lime.LimeError) -> Unit raise {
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
fn make_explanation(
  features : Array[(String, Double)],
) -> @lime.MultiExplanation {
  let weights : Array[@lime.FeatureWeight] = []
  for i in 0..<features.length() {
    let (label, weight) = features[i]
    weights.push({ index: i, label, weight, })
  }
  let entry : @lime.LabelExplanation = {
    label: 1,
    features: weights,
    intercept: 0.0,
    local_score: 0.0,
    model_score: 0.0,
    weighted_r2: 1.0,
  }
  let explanation : @lime.MultiExplanation = {
    mode: @lime.Mode::Classification,
    class_names: ["neg", "pos"],
    predictions: [0.4, 0.6],
    explanations: [entry],
  }
  explanation
}

///|
test "submodular pick covers distinct features without duplicates" {
  let explanations = [
    make_explanation([("f0", 1.0), ("common", 0.5)]),
    make_explanation([("f0", 1.0), ("common", 0.5)]),
    make_explanation([("f1", 1.0), ("f2", 1.0)]),
    make_explanation([("f3", 2.0)]),
  ]
  let result = @submodular.submodular_pick(explanations, 2)
  assert_eq(result.selected_indices, [1, 2])
  assert_eq(result.sp_explanations.length(), 2)
  assert_eq(result.explanations.length(), 4)
  assert_eq(result.sp_explanations[0].predictions, [0.4, 0.6])
  assert_eq(result.sp_explanations[1].explanations[0].features.length(), 2)
  let all_indices = @submodular.submodular_pick(explanations, 4)
  assert_eq(all_indices.selected_indices.length(), 4)
  for i in 0..<4 {
    for j in (i + 1)..<4 {
      assert_true(
        all_indices.selected_indices[i] != all_indices.selected_indices[j],
      )
    }
  }
  let clamped = @submodular.submodular_pick(explanations, 99)
  assert_eq(clamped.selected_indices.length(), 4)
  let one = @submodular.submodular_pick(explanations, 1)
  assert_eq(one.selected_indices.length(), 1)
  pick_invalid(() => ignore(@submodular.submodular_pick([], 1)))
  pick_invalid(() => ignore(@submodular.submodular_pick(explanations, 0)))
}

///|
test "submodular pick aggregates multi-label and regression explanations" {
  let first_entry : @lime.LabelExplanation = {
    label: 1,
    features: [{ index: 0, label: "f0", weight: 0.5, }],
    intercept: 0.0,
    local_score: 0.0,
    model_score: 0.0,
    weighted_r2: 1.0,
  }
  let second_entry : @lime.LabelExplanation = {
    label: 2,
    features: [{ index: 0, label: "f0", weight: 0.5, }],
    intercept: 0.0,
    local_score: 0.0,
    model_score: 0.0,
    weighted_r2: 1.0,
  }
  let multi : @lime.MultiExplanation = {
    mode: @lime.Mode::Classification,
    class_names: ["a", "b", "c"],
    predictions: [0.2, 0.3, 0.5],
    explanations: [first_entry, second_entry],
  }
  let other = make_explanation([("f1", 1.0)])
  let result = @submodular.submodular_pick([multi, other], 2)
  assert_eq(result.selected_indices, [1, 0])
  let reg_entry : @lime.LabelExplanation = {
    label: 0,
    features: [{ index: 0, label: "g0", weight: 1.0, }],
    intercept: 0.0,
    local_score: 0.0,
    model_score: 0.0,
    weighted_r2: 1.0,
  }
  let regression : @lime.MultiExplanation = {
    mode: @lime.Mode::Regression,
    class_names: ["value"],
    predictions: [1.0],
    explanations: [reg_entry],
  }
  let reg_result = @submodular.submodular_pick([regression, regression], 1)
  assert_eq(reg_result.selected_indices, [1])
}

///|
test "SP-LIME samples without replacement, maps indices, and supports full data" {
  let rows = ["a", "b", "c", "d"]
  let seen = []
  let explain = fn(
    row : String,
  ) -> @lime.MultiExplanation raise @lime.LimeError {
    guard !row.is_empty() else { raise @lime.InvalidInput("empty feature") }
    seen.push(row)
    make_explanation([(row, 1.0)])
  }
  let sampled = @submodular.pick_dataset(
    rows,
    explain,
    2,
    sample_size=2,
    seed=8UL,
  )
  assert_eq(seen, sampled.candidate_indices.map(i => rows[i]))
  assert_true(sampled.selected_rows[0] != sampled.selected_rows[1])
  for i in 0..<2 {
    assert_eq(
      rows[sampled.selected_rows[i]],
      sampled.selection.sp_explanations[i].explanations[0].features[0].label,
    )
  }
  let repeated = @submodular.pick_dataset(
    rows,
    explain,
    2,
    sample_size=2,
    seed=8UL,
  )
  assert_eq(sampled.selected_rows, repeated.selected_rows)
  let full = @submodular.pick_dataset(rows, explain, 2)
  assert_eq(full.candidate_indices, [0, 1, 2, 3])
}
