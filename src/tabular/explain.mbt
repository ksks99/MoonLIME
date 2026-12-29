///|
/// Numeric features. Rows in background must match the sample width.
///
/// Algorithm (a documented simplification of upstream LIME):
/// - The interpretable representation is the standardized coordinate
///   z_j = (x_j - mean_j) / std_j, using population statistics of background.
/// - Background features with (near-)zero std are constant: they keep the
///   sample's raw value, are not perturbed, and are omitted from the surrogate.
/// - Row 0 is the original sample. Each remaining row perturbs every active
///   feature around the sample using Normal(0, 0.5^2) noise in z space.
/// - Distance is Euclidean in z space; kernel width is 0.75 * sqrt(p_active);
///   weights are exp(-(d / kernel_width)^2) (not renormalized).
/// - A weighted ridge surrogate (alpha = 1) selects at most max_features
///   columns by absolute coefficient and is refitted on that subset.
const TABULAR_PERTURB_SCALE : Double = 0.5

///|
const TABULAR_KERNEL_FACTOR : Double = 0.75

///|
const CONSTANT_TOL : Double = 1.0e-12

///|
fn abs_double(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
priv struct Rng {
  mut state : UInt64
}

///|
/// SplitMix64: deterministic across targets and independent of platform RNG.
fn Rng::new(seed : UInt64) -> Rng {
  { state: seed, }
}

///|
fn Rng::next_u64(self : Rng) -> UInt64 {
  self.state += 0x9E3779B97F4A7C15UL
  let mut z = self.state
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL
  z ^ (z >> 31)
}

///|
fn Rng::next_double(self : Rng) -> Double {
  let bits = self.next_u64() >> 11
  bits.to_double() / 9007199254740992.0
}

///|
fn Rng::next_normal(self : Rng) -> Double {
  let mut u1 = self.next_double()
  while u1 <= 1.0e-15 {
    u1 = self.next_double()
  }
  let u2 = self.next_double()
  (-2.0 * @math.ln(u1)).sqrt() * @math.cos(2.0 * @math.PI * u2)
}

///|
fn validate_inputs(
  sample : Array[Double],
  background : Array[Array[Double]],
  config : @lime.Config,
) -> Unit raise @lime.LimeError {
  config.validate()
  guard !sample.is_empty() else { raise @lime.InvalidInput("missing sample") }
  guard !background.is_empty() else {
    raise @lime.InvalidInput("missing background")
  }
  for value in sample {
    guard value.is_finite() else {
      raise @lime.InvalidInput("sample values must be finite")
    }
  }
  for row in background {
    guard row.length() == sample.length() else {
      raise @lime.InvalidInput("background width mismatch")
    }
    for value in row {
      guard value.is_finite() else {
        raise @lime.InvalidInput("background values must be finite")
      }
    }
  }
}

///|
fn background_stats(
  background : Array[Array[Double]],
) -> (Array[Double], Array[Double]) {
  let count = background.length()
  let width = background[0].length()
  let mean = Array::make(width, 0.0)
  for row in background {
    for j in 0..<width {
      mean[j] += row[j]
    }
  }
  let denom = count.to_double()
  for j in 0..<width {
    mean[j] /= denom
  }
  let std = Array::make(width, 0.0)
  for row in background {
    for j in 0..<width {
      let delta = row[j] - mean[j]
      std[j] += delta * delta
    }
  }
  for j in 0..<width {
    std[j] = (std[j] / denom).sqrt()
  }
  (mean, std)
}

///|
/// Explain a single row using a rectangular background and one scalar prediction per row.
pub fn explain(
  sample : Array[Double],
  background : Array[Array[Double]],
  predict : (Array[Array[Double]]) -> Array[Double] raise @lime.LimeError,
  config~ : @lime.Config = @lime.defaults(),
) -> @lime.Explanation raise @lime.LimeError {
  validate_inputs(sample, background, config)
  let width = sample.length()
  let (mean, std) = background_stats(background)
  let active : Array[Int32] = []
  for j in 0..<width {
    let scale = if abs_double(mean[j]) > 1.0 {
      abs_double(mean[j])
    } else {
      1.0
    }
    if std[j] > CONSTANT_TOL * scale {
      active.push(j)
    }
  }
  let active_count = active.length()
  let sample_z = Array::make(active_count, 0.0)
  for k in 0..<active_count {
    let j = active[k]
    sample_z[k] = (sample[j] - mean[j]) / std[j]
  }
  let rng = Rng::new(config.seed)
  let raw_rows : Array[Array[Double]] = []
  let design : Array[Array[Double]] = []
  raw_rows.push(sample.copy())
  design.push(sample_z.copy())
  for _ in 1..<config.samples {
    let raw = sample.copy()
    let zrow = sample_z.copy()
    for k in 0..<active_count {
      let j = active[k]
      let noise = rng.next_normal() * TABULAR_PERTURB_SCALE
      zrow[k] = sample_z[k] + noise
      raw[j] = sample[j] + noise * std[j]
    }
    raw_rows.push(raw)
    design.push(zrow)
  }
  let scores = @lime.predict_batch(raw_rows, predict)
  let model_score = scores[0]
  if active_count == 0 {
    let mut score_mean = 0.0
    for score in scores {
      score_mean += score
    }
    score_mean /= scores.length().to_double()
    let mut sse = 0.0
    for score in scores {
      let delta = score - score_mean
      sse += delta * delta
    }
    let weighted_r2 = if sse <= 0.0 { 1.0 } else { 0.0 }
    let result : @lime.Explanation = {
      features: [],
      intercept: score_mean,
      model_score,
      local_score: score_mean,
      weighted_r2,
    }
    return result
  }
  let kernel_width = TABULAR_KERNEL_FACTOR * active_count.to_double().sqrt()
  let weights = Array::make(config.samples, 0.0)
  for i in 0..<config.samples {
    let mut dist_sq = 0.0
    for k in 0..<active_count {
      let diff = design[i][k] - sample_z[k]
      dist_sq += diff * diff
    }
    let ratio = dist_sq.sqrt() / kernel_width
    weights[i] = @math.exp(-(ratio * ratio))
  }
  let initial = @surrogate.fit(design, scores, weights, alpha=1.0)
  let order = Array::makei(active_count, i => i)
  order.sort_by((left, right) => {
    let a = abs_double(initial.coefficients[left])
    let b = abs_double(initial.coefficients[right])
    if a > b {
      -1
    } else if a < b {
      1
    } else if left < right {
      -1
    } else if left > right {
      1
    } else {
      0
    }
  })
  let selected_count = if config.max_features < active_count {
    config.max_features
  } else {
    active_count
  }
  let selected : Array[Int32] = []
  for i in 0..<selected_count {
    selected.push(order[i])
  }
  let selected_design = Array::makei(config.samples, i => {
    let row = Array::make(selected_count, 0.0)
    for s in 0..<selected_count {
      row[s] = design[i][selected[s]]
    }
    row
  })
  let refit = @surrogate.fit(selected_design, scores, weights, alpha=1.0)
  let mut local_score = refit.intercept
  for s in 0..<selected_count {
    local_score += sample_z[selected[s]] * refit.coefficients[s]
  }
  let features : Array[@lime.FeatureWeight] = []
  for s in 0..<selected_count {
    let original_index = active[selected[s]]
    features.push({
      index: original_index,
      label: "feature_\{original_index}",
      weight: refit.coefficients[s],
    })
  }
  features.sort_by((left, right) => {
    let a = abs_double(left.weight)
    let b = abs_double(right.weight)
    if a > b {
      -1
    } else if a < b {
      1
    } else if left.index < right.index {
      -1
    } else if left.index > right.index {
      1
    } else {
      0
    }
  })
  let result : @lime.Explanation = {
    features,
    intercept: refit.intercept,
    model_score,
    local_score,
    weighted_r2: refit.weighted_r2,
  }
  result
}
