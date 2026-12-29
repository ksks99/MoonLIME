///|
pub(all) enum LarsMethod {
  Lar
  Lasso
}

///|
pub(all) struct LarsPath {
  alphas : Array[Double]
  coefficients : Array[Array[Double]]
  intercepts : Array[Double]
  intercept : Double
  n_iter : Int32
}

///|
fn solve_active_system(
  matrix : Array[Array[Double]],
  rhs : Array[Double],
) -> Array[Double] raise @lime.LimeError {
  let size = matrix.length()
  let a = matrix.map(row => row.copy())
  let b = rhs.copy()
  for column in 0..<size {
    let mut pivot = column
    let mut best = abs_double(a[column][column])
    for row in (column + 1)..<size {
      let value = abs_double(a[row][column])
      if value > best {
        best = value
        pivot = row
      }
    }
    guard best > 1.0e-15 else {
      raise @lime.LimeError::InvalidInput("singular active set in LARS path")
    }
    if pivot != column {
      let temp_row = a[column]
      a[column] = a[pivot]
      a[pivot] = temp_row
      let temp = b[column]
      b[column] = b[pivot]
      b[pivot] = temp
    }
    for row in (column + 1)..<size {
      let factor = a[row][column] / a[column][column]
      if factor != 0.0 {
        for j in column..<size {
          a[row][j] -= factor * a[column][j]
        }
        b[row] -= factor * b[column]
      }
    }
  }
  let result = Array::make(size, 0.0)
  for step in 0..<size {
    let i = size - 1 - step
    let mut sum = b[i]
    for j in (i + 1)..<size {
      sum -= a[i][j] * result[j]
    }
    result[i] = sum / a[i][i]
  }
  result
}

///|
fn remove_at(values : Array[Double], position : Int32) -> Array[Double] {
  let result : Array[Double] = []
  for i in 0..<values.length() {
    if i != position {
      result.push(values[i])
    }
  }
  result
}

///|
fn remove_int_at(values : Array[Int32], position : Int32) -> Array[Int32] {
  let result : Array[Int32] = []
  for i in 0..<values.length() {
    if i != position {
      result.push(values[i])
    }
  }
  result
}

///|
fn compute_correlations(
  matrix : Array[Array[Double]],
  residual : Array[Double],
) -> Array[Double] {
  let rows = matrix.length()
  let width = matrix[0].length()
  let result = Array::make(width, 0.0)
  for j in 0..<width {
    let mut sum = 0.0
    for i in 0..<rows {
      sum += matrix[i][j] * residual[i]
    }
    result[j] = sum
  }
  result
}

///|
fn max_abs(values : Array[Double]) -> Double {
  let mut best = 0.0
  for value in values {
    let magnitude = abs_double(value)
    if magnitude > best {
      best = magnitude
    }
  }
  best
}

///|
/// Standard LARS / LARS-LASSO path (Efron et al.) in pure MoonBit.
///
/// Returns `alphas` (active correlation magnitude `C` at each path state) and
/// `coefficients` in the original feature scale, including the initial zero
/// row at index 0. For `Lasso`, coefficients that cross zero are removed from
/// the active set; for `Lar`, all entered features stay active.
/// `fit_intercept` centers columns/labels; `normalize` scales each column to
/// unit L2 norm (coefficients are rescaled back).
pub fn lars_path(
  x : Array[Array[Double]],
  y : Array[Double],
  path_method~ : LarsMethod = Lasso,
  max_iter~ : Int32 = 0,
  fit_intercept~ : Bool = true,
  normalize~ : Bool = true,
  eps~ : Double = 1.0e-12,
) -> LarsPath raise @lime.LimeError {
  guard !x.is_empty() else {
    raise @lime.LimeError::InvalidInput("LARS design must not be empty")
  }
  let rows = x.length()
  let width = x[0].length()
  guard width > 0 else {
    raise @lime.LimeError::InvalidInput("LARS design must have columns")
  }
  guard y.length() == rows else {
    raise @lime.LimeError::InvalidInput("LARS labels length mismatch")
  }
  for row in x {
    guard row.length() == width else {
      raise @lime.LimeError::InvalidInput(
        "LARS design rows must have equal width",
      )
    }
    for value in row {
      guard value.is_finite() else {
        raise @lime.LimeError::InvalidInput("LARS design values must be finite")
      }
    }
  }
  for value in y {
    guard value.is_finite() else {
      raise @lime.LimeError::InvalidInput("LARS labels must be finite")
    }
  }
  let x_means = Array::make(width, 0.0)
  let mut y_mean = 0.0
  if fit_intercept {
    for j in 0..<width {
      let mut sum = 0.0
      for i in 0..<rows {
        sum += x[i][j]
      }
      x_means[j] = sum / rows.to_double()
    }
    let mut sum = 0.0
    for value in y {
      sum += value
    }
    y_mean = sum / rows.to_double()
  }
  let work = Array::makei(rows, _ => Array::make(width, 0.0))
  let norms = Array::make(width, 1.0)
  for j in 0..<width {
    let mut square = 0.0
    for i in 0..<rows {
      let centered = if fit_intercept { x[i][j] - x_means[j] } else { x[i][j] }
      work[i][j] = centered
      square += centered * centered
    }
    let norm = square.sqrt()
    if normalize {
      if norm > 0.0 {
        norms[j] = norm
        for i in 0..<rows {
          work[i][j] /= norm
        }
      } else {
        norms[j] = 1.0
      }
    }
  }
  let yw = Array::makei(rows, i => {
    if fit_intercept {
      y[i] - y_mean
    } else {
      y[i]
    }
  })
  let beta = Array::make(width, 0.0)
  let residual = yw.copy()
  let max_steps = if max_iter > 0 { max_iter } else { 10 * width + 10 }
  let initial_corr = compute_correlations(work, residual)
  let initial_c = max_abs(initial_corr)
  let alphas : Array[Double] = [initial_c]
  let coefficients : Array[Array[Double]] = [Array::make(width, 0.0)]
  let initial_intercept = if fit_intercept { y_mean } else { 0.0 }
  let intercepts : Array[Double] = [initial_intercept]
  if initial_c <= eps {
    return {
      alphas,
      coefficients,
      intercepts,
      intercept: initial_intercept,
      n_iter: 0,
    }
  }
  let mut active : Array[Int32] = []
  let mut signs : Array[Double] = []
  let mut iterations = 0
  let mut stopped = false
  while iterations < max_steps && !stopped {
    let correlations = compute_correlations(work, residual)
    if active.is_empty() {
      let mut best_j = 0
      let mut best_abs = -1.0
      for j in 0..<width {
        let magnitude = abs_double(correlations[j])
        if magnitude > best_abs {
          best_abs = magnitude
          best_j = j
        }
      }
      if best_abs <= eps {
        break
      }
      active.push(best_j)
      signs.push(if correlations[best_j] >= 0.0 { 1.0 } else { -1.0 })
    }
    let mut c_value = 0.0
    for j in active {
      let magnitude = abs_double(correlations[j])
      if magnitude > c_value {
        c_value = magnitude
      }
    }
    if c_value <= eps {
      break
    }
    let k = active.length()
    let gram = Array::makei(k, _ => Array::make(k, 0.0))
    for a in 0..<k {
      for b in 0..<k {
        let feature_a = active[a]
        let feature_b = active[b]
        let mut sum = 0.0
        for i in 0..<rows {
          sum += work[i][feature_a] * work[i][feature_b]
        }
        gram[a][b] = sum
      }
    }
    let direction = solve_active_system(gram, signs)
    let fitted_direction = Array::make(rows, 0.0)
    for i in 0..<rows {
      let mut sum = 0.0
      for a in 0..<k {
        sum += work[i][active[a]] * direction[a]
      }
      fitted_direction[i] = sum
    }
    let infinity = 1.0 / 0.0
    let mut gamma = infinity
    let mut add_feature = -1
    let mut add_sign = 1.0
    let mut drop_position = -1
    for j in 0..<width {
      if contains_index(active, j) {
        continue
      }
      let mut a_j = 0.0
      for i in 0..<rows {
        a_j += work[i][j] * fitted_direction[i]
      }
      let c_j = correlations[j]
      let denominator_plus = 1.0 - a_j
      if denominator_plus > eps {
        let candidate = (c_value - c_j) / denominator_plus
        if candidate >= 0.0 && candidate < gamma - eps {
          gamma = candidate
          add_feature = j
          add_sign = 1.0
          drop_position = -1
        }
      }
      let denominator_minus = 1.0 + a_j
      if denominator_minus > eps {
        let candidate = (c_value + c_j) / denominator_minus
        if candidate >= 0.0 && candidate < gamma - eps {
          gamma = candidate
          add_feature = j
          add_sign = -1.0
          drop_position = -1
        }
      }
    }
    match path_method {
      Lasso =>
        for a in 0..<k {
          let feature = active[a]
          let d_a = direction[a]
          let b_a = beta[feature]
          if abs_double(d_a) > eps && b_a * d_a < 0.0 {
            let candidate = -b_a / d_a
            if candidate > 0.0 && candidate < gamma - eps {
              gamma = candidate
              drop_position = a
              add_feature = -1
            }
          }
        }
      Lar => ()
    }
    if !(gamma < infinity) {
      gamma = c_value
      add_feature = -1
      drop_position = -1
    }
    if gamma < 0.0 {
      gamma = 0.0
    }
    for a in 0..<k {
      beta[active[a]] += gamma * direction[a]
    }
    for i in 0..<rows {
      let mut prediction = 0.0
      for j in 0..<width {
        prediction += work[i][j] * beta[j]
      }
      residual[i] = yw[i] - prediction
    }
    if drop_position >= 0 {
      let removed = active[drop_position]
      beta[removed] = 0.0
      active = remove_int_at(active, drop_position)
      signs = remove_at(signs, drop_position)
    } else if add_feature >= 0 {
      active.push(add_feature)
      let mut dot = 0.0
      for i in 0..<rows {
        dot += work[i][add_feature] * residual[i]
      }
      let sign = if abs_double(dot) > eps {
        if dot > 0.0 {
          1.0
        } else {
          -1.0
        }
      } else {
        add_sign
      }
      signs.push(sign)
    }
    iterations += 1
    let next_corr = compute_correlations(work, residual)
    let next_c = max_abs(next_corr)
    alphas.push(next_c)
    let original_beta = Array::make(width, 0.0)
    for j in 0..<width {
      original_beta[j] = if normalize { beta[j] / norms[j] } else { beta[j] }
    }
    coefficients.push(original_beta)
    let mut step_intercept = 0.0
    if fit_intercept {
      step_intercept = y_mean
      for j in 0..<width {
        step_intercept -= x_means[j] * original_beta[j]
      }
    }
    intercepts.push(step_intercept)
    if next_c <= eps {
      stopped = true
    }
  }
  let final_index = coefficients.length() - 1
  let intercept = intercepts[final_index]
  { alphas, coefficients, intercepts, intercept, n_iter: iterations, }
}
