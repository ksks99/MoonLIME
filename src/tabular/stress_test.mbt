///|
test "stress 20000 dense perturbations with 16 features" {
  let train = Array::makei(100, i => {
    Array::makei(16, j => ((i + j) % 17).to_double())
  })
  let model = @tabular.LimeTabularExplainer::new(
    train,
    discretize_continuous=false,
    seed=32UL,
  )
  let counts = []
  let exp = model.explain_instance(
    train[0],
    rows => {
      counts.push(rows.length())
      rows.map(r => {
        let p = sigmoid((r[7] - 8.0) / 4.0)
        [1.0 - p, p]
      })
    },
    labels=[1],
    num_samples=20000,
    num_features=8,
  )
  assert_eq(counts, [20000])
  assert_eq(exp.explanations[0].features[0].index, 7)
  assert_true(exp.explanations[0].features[0].weight > 0.0)
}
