///|
fn bench_surrogate_workload() -> Unit {
  ignore(
    @surrogate.fit(
      [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 2.0]],
      [1.0, 3.0, 2.0, 4.0, 7.0],
      [1.0, 1.0, 1.0, 1.0, 1.0],
    ),
  ) catch {
    _ => abort("benchmark workload failed")
  }
}

///|
fn bench_lars_workload() -> Unit {
  ignore(
    @base.lars_path(
      [[1.0, 0.6, 0.6], [0.0, 0.8, -0.7], [0.0, 0.0, 0.3872983346]],
      [2.2, 0.1, 0.3872983346],
      path_method=@base.LarsMethod::Lasso,
      fit_intercept=false,
      normalize=false,
    ),
  ) catch {
    _ => abort("benchmark workload failed")
  }
}

///|
fn bench_tabular_workload() -> Unit {
  let training = [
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
  ]
  try {
    let explainer = @tab.LimeTabularExplainer::new(
      training,
      mode=@lime.Mode::Classification,
      feature_names=["x", "y"],
      class_names=["neg", "pos"],
      discretize_continuous=false,
      seed=1UL,
    )
    ignore(
      explainer.explain_instance(
        [1.0, 1.0],
        rows => {
          guard !rows.is_empty() else {
            raise @lime.LimeError::InvalidInput("empty batch")
          }
          rows.map(row => {
            let probability = 0.5 + 0.1 * row[0] - 0.1 * row[1]
            [1.0 - probability, probability]
          })
        },
        labels=[1],
        num_features=2,
        num_samples=100,
      ),
    )
  } catch {
    _ => abort("benchmark workload failed")
  }
}

///|
fn bench_text_workload() -> Unit {
  try {
    let explainer = @txt.LimeTextExplainer::new(
      class_names=["neg", "pos"],
      seed=1UL,
    )
    ignore(
      explainer.explain_instance(
        "good movie very good",
        texts => {
          guard !texts.is_empty() else {
            raise @lime.LimeError::InvalidInput("empty batch")
          }
          texts.map(text => {
            let probability = if text.contains("good") { 0.8 } else { 0.2 }
            [1.0 - probability, probability]
          })
        },
        labels=[1],
        num_features=2,
        num_samples=100,
      ),
    )
  } catch {
    _ => abort("benchmark workload failed")
  }
}

///|
fn bench_segmentation_workload() -> Unit {
  let pixels = Array::make(6 * 6 * 3, 0.5)
  try {
    let image = @img.Image::new(6, 6, 3, pixels)
    ignore(@img.slic_segmentation(image, n_segments=4, max_iter=3))
  } catch {
    _ => abort("benchmark workload failed")
  }
}

///|
fn main {
  let bencher = @bench.Bench()
  bencher.bench(name="surrogate.fit", count=20, fn() {
    bench_surrogate_workload()
  })
  bencher.bench(name="base.lars_path", count=20, fn() { bench_lars_workload() })
  bencher.bench(name="tabular.explain_instance", count=3, fn() {
    bench_tabular_workload()
  })
  bencher.bench(name="text.explain_instance", count=3, fn() {
    bench_text_workload()
  })
  bencher.bench(name="image.slic_segmentation", count=5, fn() {
    bench_segmentation_workload()
  })
  println(bencher.dump_summaries())
}
