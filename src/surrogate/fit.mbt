///|
/// Fit a local weighted ridge model. Column indices refer to design.
///
/// The objective is
///   sum_i w_i (y_i - b - x_i . beta)^2 + alpha * ||beta||^2,
/// with the intercept `b` left unpenalized.
///
/// The intercept is eliminated by weighted centering, then the centered
/// problem is solved as a least-squares system with `sqrt(alpha)` appended
/// below the design. A Householder QR factorization with column pivoting is
/// used instead of forming a normal-equation inverse. When a column is
/// linearly dependent (only possible with `alpha == 0`), the pivot rule keeps
/// a maximal independent subset and sets the remaining coefficients to zero.
/// A zero weighted variance in `scores` gives `weighted_r2 = 1.0`.
pub(all) struct Fit {
  coefficients : Array[Double]
  intercept : Double
  weighted_r2 : Double
}

///|
fn check_finite(value : Double, what : String) -> Unit raise @lime.LimeError {
  guard value.is_finite() else {
    raise @lime.InvalidInput("\{what} must be finite")
  }
}

///|
fn validate_inputs(
  design : Array[Array[Double]],
  scores : Array[Double],
  weights : Array[Double],
) -> (Int32, Int32, Double) raise @lime.LimeError {
  guard !design.is_empty() else {
    raise @lime.InvalidInput("design must not be empty")
  }
  let n = design.length()
  let p = design[0].length()
  guard p > 0 else {
    raise @lime.InvalidInput("design must have at least one column")
  }
  guard scores.length() == n else {
    raise @lime.InvalidInput("scores length must match design rows")
  }
  guard weights.length() == n else {
    raise @lime.InvalidInput("weights length must match design rows")
  }
  for i in 0..<n {
    let row = design[i]
    guard row.length() == p else {
      raise @lime.InvalidInput("design rows must have equal width")
    }
    for value in row {
      check_finite(value, "design value")
    }
    check_finite(scores[i], "score")
    check_finite(weights[i], "weight")
    guard weights[i] >= 0.0 else {
      raise @lime.InvalidInput("weights must be non-negative")
    }
  }
  let mut weight_sum = 0.0
  for weight in weights {
    weight_sum += weight
  }
  guard weight_sum > 0.0 else {
    raise @lime.InvalidInput("weights must have positive sum")
  }
  (n, p, weight_sum)
}

///|
/// Least-squares solve via Householder QR with column pivoting.
/// Returns a coefficient array of the same width as `a[0]`; free columns of a
/// rank-deficient system receive zero.
fn solve_least_squares(
  a_in : Array[Array[Double]],
  y_in : Array[Double],
) -> Array[Double] {
  let m = a_in.length()
  let n = a_in[0].length()
  // Both buffers are private centered workspaces allocated by fit.
  let a = a_in
  let y = y_in
  let perm = Array::makei(n, i => i)
  let mut max_norm_sq = 0.0
  for j in 0..<n {
    let mut sum = 0.0
    for i in 0..<m {
      sum += a[i][j] * a[i][j]
    }
    if sum > max_norm_sq {
      max_norm_sq = sum
    }
  }
  let tol = 1.0e-12 * max_norm_sq.sqrt()
  let steps = if m < n { m } else { n }
  let mut rank = 0
  for k in 0..<steps {
    let mut best_col = k
    let mut best_sq = -1.0
    for j in k..<n {
      let mut sum = 0.0
      for i in k..<m {
        sum += a[i][j] * a[i][j]
      }
      if sum > best_sq {
        best_sq = sum
        best_col = j
      }
    }
    let pivot_norm = best_sq.sqrt()
    if !(pivot_norm > tol) {
      break
    }
    if best_col != k {
      for i in 0..<m {
        let tmp = a[i][k]
        a[i][k] = a[i][best_col]
        a[i][best_col] = tmp
      }
      let tmp_idx = perm[k]
      perm[k] = perm[best_col]
      perm[best_col] = tmp_idx
    }
    let x0 = a[k][k]
    let alpha = if x0 >= 0.0 { -pivot_norm } else { pivot_norm }
    let v0 = x0 - alpha
    // Normalize the Householder vector so u[0] = 1 and store its tail in
    // column k below the diagonal.
    let mut u_sq = 1.0
    for i in (k + 1)..<m {
      let u = a[i][k] / v0
      a[i][k] = u
      u_sq += u * u
    }
    let beta = 2.0 / u_sq
    for j in (k + 1)..<n {
      let mut dot = a[k][j]
      for i in (k + 1)..<m {
        dot += a[i][k] * a[i][j]
      }
      let scale = beta * dot
      a[k][j] -= scale
      for i in (k + 1)..<m {
        a[i][j] -= scale * a[i][k]
      }
    }
    let mut dot = y[k]
    for i in (k + 1)..<m {
      dot += a[i][k] * y[i]
    }
    let scale = beta * dot
    y[k] -= scale
    for i in (k + 1)..<m {
      y[i] -= scale * a[i][k]
    }
    a[k][k] = alpha
    rank = k + 1
  }
  let z = Array::make(n, 0.0)
  for step in 0..<rank {
    let i = rank - 1 - step
    let mut sum = y[i]
    for j in (i + 1)..<rank {
      sum -= a[i][j] * z[j]
    }
    z[i] = sum / a[i][i]
  }
  let result = Array::make(n, 0.0)
  for k in 0..<rank {
    result[perm[k]] = z[k]
  }
  result
}

///|
/// Fit a weighted linear model with an unpenalized intercept. Set alpha to zero for least squares.
pub fn fit(
  design : Array[Array[Double]],
  scores : Array[Double],
  weights : Array[Double],
  alpha~ : Double = 1.0,
) -> Fit raise @lime.LimeError {
  guard alpha.is_finite() && alpha >= 0.0 else {
    raise @lime.InvalidInput("invalid alpha")
  }
  let (n, p, weight_sum) = validate_inputs(design, scores, weights)
  let x_mean = Array::make(p, 0.0)
  let mut y_mean = 0.0
  for i in 0..<n {
    let weight = weights[i]
    for j in 0..<p {
      x_mean[j] += weight * design[i][j]
    }
    y_mean += weight * scores[i]
  }
  for j in 0..<p {
    x_mean[j] /= weight_sum
  }
  y_mean /= weight_sum
  let mut sst = 0.0
  for i in 0..<n {
    let delta = scores[i] - y_mean
    sst += weights[i] * delta * delta
  }
  let beta = if n >= 8192 && n / p >= 8 {
    // Insert weighted rows using Givens rotations. R and the transformed
    // right-hand side require O(p²) workspace independent of sample count.
    let r = Array::makei(p, _ => Array::make(p, 0.0))
    let z = Array::make(p, 0.0)
    for j in 0..<p {
      r[j][j] = alpha.sqrt()
    }
    let row = Array::make(p, 0.0)
    for i in 0..<n {
      let w = weights[i].sqrt()
      if w == 0.0 {
        continue
      }
      for j in 0..<p {
        row[j] = w * (design[i][j] - x_mean[j])
      }
      let mut value = w * (scores[i] - y_mean)
      for j in 0..<p {
        let x = r[j][j]
        let y = row[j]
        if y == 0.0 {
          continue
        }
        let ay = if y < 0.0 { -y } else { y }
        let base = if x > ay { x } else { ay }
        let u = x / base
        let v = y / base
        let norm = (u * u + v * v).sqrt()
        let c = u / norm
        let sn = v / norm
        r[j][j] = base * norm
        for k in (j + 1)..<p {
          let old = r[j][k]
          r[j][k] = c * old + sn * row[k]
          row[k] = c * row[k] - sn * old
        }
        let old = z[j]
        z[j] = c * old + sn * value
        value = c * value - sn * old
      }
    }
    // Preserve column pivoting and the existing rank-deficiency policy.
    solve_least_squares(r, z)
  } else {
    let m = n + p
    let a = Array::makei(m, _ => Array::make(p, 0.0))
    let rhs = Array::make(m, 0.0)
    let sqrt_alpha = alpha.sqrt()
    for i in 0..<n {
      let sqrt_weight = weights[i].sqrt()
      for j in 0..<p {
        a[i][j] = sqrt_weight * (design[i][j] - x_mean[j])
      }
      rhs[i] = sqrt_weight * (scores[i] - y_mean)
    }
    for j in 0..<p {
      a[n + j][j] = sqrt_alpha
    }
    solve_least_squares(a, rhs)
  }
  let mut intercept = y_mean
  for j in 0..<p {
    intercept -= x_mean[j] * beta[j]
  }
  let mut sse = 0.0
  for i in 0..<n {
    let mut prediction = intercept
    for j in 0..<p {
      prediction += design[i][j] * beta[j]
    }
    let residual = scores[i] - prediction
    sse += weights[i] * residual * residual
  }
  let weighted_r2 = if sst <= 0.0 { 1.0 } else { 1.0 - sse / sst }
  { coefficients: beta, intercept, weighted_r2, }
}
