///|
fn lars_abs(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
fn lars_close(
  actual : Double,
  expected : Double,
  tolerance : Double,
) -> Unit raise {
  assert_true(lars_abs(actual - expected) <= tolerance)
}

///|
fn lars_invalid(run : () -> Unit raise @lime.LimeError) -> Unit raise {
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
test "lars path on orthonormal design has exact piecewise coefficients" {
  let x = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
  let y = [1.0, 0.5, -0.25]
  let path = @base.lars_path(
    x,
    y,
    path_method=@base.LarsMethod::Lar,
    fit_intercept=false,
    normalize=false,
    max_iter=20,
  )
  assert_eq(path.n_iter, 3)
  assert_eq(path.alphas, [1.0, 0.5, 0.25, 0.0])
  assert_eq(path.intercepts, [0.0, 0.0, 0.0, 0.0])
  assert_eq(path.coefficients.length(), 4)
  lars_close(path.coefficients[0][0], 0.0, 1.0e-12)
  lars_close(path.coefficients[1][0], 0.5, 1.0e-12)
  lars_close(path.coefficients[1][1], 0.0, 1.0e-12)
  lars_close(path.coefficients[2][0], 0.75, 1.0e-12)
  lars_close(path.coefficients[2][1], 0.25, 1.0e-12)
  lars_close(path.coefficients[2][2], 0.0, 1.0e-12)
  lars_close(path.coefficients[3][0], 1.0, 1.0e-12)
  lars_close(path.coefficients[3][1], 0.5, 1.0e-12)
  lars_close(path.coefficients[3][2], -0.25, 1.0e-12)
  let truncated = @base.lars_path(
    x,
    y,
    path_method=@base.LarsMethod::Lasso,
    fit_intercept=false,
    normalize=false,
    max_iter=1,
  )
  assert_eq(truncated.n_iter, 1)
  assert_eq(truncated.coefficients.length(), 2)
}

///|
fn lasso_fixture_x() -> Array[Array[Double]] {
  [
    [1.0, 0.5, 0.2],
    [2.0, 1.5, 0.1],
    [1.5, 0.2, 1.0],
    [0.5, 1.0, 2.0],
    [2.5, 2.0, 0.5],
    [0.2, 1.8, 1.2],
    [1.2, 0.7, 0.9],
    [2.2, 1.1, 1.8],
  ]
}

///|
fn lasso_fixture_y() -> Array[Double] {
  [2.0, 3.6, 2.2, 2.5, 4.4, 2.0, 2.4, 4.0]
}

///|
test "lars-lasso path satisfies KKT conditions at every step" {
  let x = lasso_fixture_x()
  let y = lasso_fixture_y()
  let path = @base.lars_path(
    x,
    y,
    path_method=@base.LarsMethod::Lasso,
    fit_intercept=true,
    normalize=false,
    max_iter=50,
  )
  assert_true(path.n_iter >= 1)
  for step in 1..<path.coefficients.length() {
    let beta = path.coefficients[step]
    let intercept = path.intercepts[step]
    let alpha = path.alphas[step]
    for row in 0..<x.length() {
      let mut prediction = intercept
      for j in 0..<3 {
        prediction += x[row][j] * beta[j]
      }
      ignore(prediction)
    }
    let correlations = Array::make(3, 0.0)
    for j in 0..<3 {
      let mut sum = 0.0
      for row in 0..<x.length() {
        let mut prediction = intercept
        for k in 0..<3 {
          prediction += x[row][k] * beta[k]
        }
        sum += x[row][j] * (y[row] - prediction)
      }
      correlations[j] = sum
    }
    let mut max_correlation = 0.0
    for value in correlations {
      if lars_abs(value) > max_correlation {
        max_correlation = lars_abs(value)
      }
    }
    lars_close(max_correlation, alpha, 1.0e-8)
    if alpha > 1.0e-8 {
      for j in 0..<3 {
        if lars_abs(beta[j]) > 1.0e-9 {
          lars_close(lars_abs(correlations[j]), alpha, 1.0e-8)
          assert_true(
            (beta[j] > 0.0 && correlations[j] > 0.0) ||
            (beta[j] < 0.0 && correlations[j] < 0.0),
          )
        } else {
          assert_true(lars_abs(correlations[j]) <= alpha + 1.0e-8)
        }
      }
    }
  }
}

///|
test "lasso path handles zero-crossing drops" {
  let x = [[1.0, 0.6, 0.6], [0.0, 0.8, -0.7], [0.0, 0.0, 0.3872983346207417]]
  let y = [2.2, 0.1, 0.3872983346207417]
  let path = @base.lars_path(
    x,
    y,
    path_method=@base.LarsMethod::Lasso,
    fit_intercept=false,
    normalize=false,
    max_iter=20,
  )
  let mut saw_zero_after_nonzero = false
  let mut was_nonzero = false
  for step in 0..<path.coefficients.length() {
    let beta = path.coefficients[step]
    let first_nonzero = lars_abs(beta[0]) > 1.0e-9
    if was_nonzero && !first_nonzero {
      saw_zero_after_nonzero = true
    }
    was_nonzero = first_nonzero
  }
  assert_true(saw_zero_after_nonzero)
}

///|
test "lars rejects invalid inputs" {
  lars_invalid(() => ignore(@base.lars_path([], [1.0])))
  lars_invalid(() => ignore(@base.lars_path([[1.0]], [1.0, 2.0])))
  lars_invalid(() => ignore(@base.lars_path([[1.0, 2.0], [1.0]], [1.0, 2.0])))
  lars_invalid(() => ignore(@base.lars_path([[0.0 / 0.0]], [1.0])))
  lars_invalid(() => ignore(@base.lars_path([[1.0]], [0.0 / 0.0])))
}
