///|
fn main {
  let train = Array::makei(100, i => {
    Array::makei(16, j => ((i + j) % 17).to_double())
  })
  let result = try {
    let model = @tabular.LimeTabularExplainer::new(
      train,
      discretize_continuous=false,
      seed=32UL,
    )
    model.explain_instance(
      train[0],
      rows => {
        if rows.length() != 200000 {
          abort("expected 200000 predictions")
        }
        rows.map(r => {
          let p = 1.0 / (1.0 + @math.exp(-(r[7] - 8.0) / 4.0))
          [1.0 - p, p]
        })
      },
      labels=[1],
      num_samples=200000,
      num_features=8,
    )
  } catch {
    _ => abort("dense explanation failed")
  }
  let top = result.explanations[0].features[0]
  if top.index != 7 ||
    !top.weight.is_finite() ||
    top.weight < 0.24188576 ||
    top.weight > 0.24188577 {
    abort("wrong result")
  }
  println(top.weight)
}
