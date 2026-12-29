///|
fn abs_double(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
fn assert_close(
  actual : Double,
  expected : Double,
  tolerance : Double,
) -> Unit raise {
  assert_true(abs_double(actual - expected) <= tolerance)
}

///|
fn expect_invalid(run : () -> Unit raise @lime.LimeError) -> Unit raise {
  let rejected = try {
    run()
    false
  } catch {
    @lime.InvalidInput(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
test "alpha zero recovers the exact line" {
  let fit = @surrogate.fit(
    [[0.0], [1.0], [2.0]],
    [1.0, 3.0, 5.0],
    [1.0, 1.0, 1.0],
    alpha=0.0,
  )
  assert_close(fit.intercept, 1.0, 1.0e-9)
  assert_close(fit.coefficients[0], 2.0, 1.0e-9)
  assert_close(fit.weighted_r2, 1.0, 1.0e-9)
}

///|
test "alpha two shrinks the slope and updates the intercept" {
  let fit = @surrogate.fit(
    [[0.0], [1.0], [2.0]],
    [1.0, 3.0, 5.0],
    [1.0, 1.0, 1.0],
    alpha=2.0,
  )
  assert_close(fit.intercept, 2.0, 1.0e-9)
  assert_close(fit.coefficients[0], 1.0, 1.0e-9)
  assert_close(fit.weighted_r2, 0.75, 1.0e-9)
}

///|
test "zero-weight outlier does not affect the fit" {
  let fit = @surrogate.fit(
    [[0.0], [1.0], [2.0], [100.0]],
    [1.0, 3.0, 5.0, 1000.0],
    [1.0, 1.0, 1.0, 0.0],
    alpha=0.0,
  )
  assert_close(fit.intercept, 1.0, 1.0e-9)
  assert_close(fit.coefficients[0], 2.0, 1.0e-9)
  assert_close(fit.weighted_r2, 1.0, 1.0e-9)
}

///|
test "rank deficient design keeps a finite basic fit" {
  let fit = @surrogate.fit(
    [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]],
    [1.0, 3.0, 5.0],
    [1.0, 1.0, 1.0],
    alpha=0.0,
  )
  assert_true(fit.coefficients[0].is_finite())
  assert_true(fit.coefficients[1].is_finite())
  assert_close(fit.intercept, 1.0, 1.0e-9)
  assert_close(fit.weighted_r2, 1.0, 1.0e-9)
}

///|
test "constant target reports weighted r2 of one" {
  let fit = @surrogate.fit(
    [[0.0], [1.0], [2.0]],
    [5.0, 5.0, 5.0],
    [1.0, 1.0, 1.0],
    alpha=1.0,
  )
  assert_close(fit.intercept, 5.0, 1.0e-9)
  assert_close(fit.coefficients[0], 0.0, 1.0e-9)
  assert_close(fit.weighted_r2, 1.0, 1.0e-9)
}

///|
test "two feature weighted ridge recovers coefficients" {
  let fit = @surrogate.fit(
    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    [1.0, 3.0, 2.0, 4.0],
    [1.0, 1.0, 1.0, 1.0],
    alpha=0.0,
  )
  assert_close(fit.intercept, 1.0, 1.0e-9)
  assert_close(fit.coefficients[0], 2.0, 1.0e-9)
  assert_close(fit.coefficients[1], 1.0, 1.0e-9)
  assert_close(fit.weighted_r2, 1.0, 1.0e-9)
}

///|
test "invalid surrogate inputs are rejected" {
  expect_invalid(() => ignore(@surrogate.fit([], [1.0], [1.0])))
  expect_invalid(() => ignore(@surrogate.fit([[]], [1.0], [1.0])))
  expect_invalid(() => ignore(@surrogate.fit([[1.0]], [1.0, 2.0], [1.0])))
  expect_invalid(() => ignore(@surrogate.fit([[1.0]], [1.0], [1.0, 2.0])))
  expect_invalid(() => {
    ignore(@surrogate.fit([[1.0, 2.0], [1.0]], [1.0, 2.0], [1.0, 1.0]))
  })
  expect_invalid(() => ignore(@surrogate.fit([[1.0 / 0.0]], [1.0], [1.0])))
  expect_invalid(() => ignore(@surrogate.fit([[1.0]], [0.0 / 0.0], [1.0])))
  expect_invalid(() => ignore(@surrogate.fit([[1.0]], [1.0], [0.0 / 0.0])))
  expect_invalid(() => ignore(@surrogate.fit([[1.0]], [1.0], [-1.0])))
  expect_invalid(() => ignore(@surrogate.fit([[1.0]], [1.0], [0.0])))
  expect_invalid(() => ignore(@surrogate.fit([[1.0]], [1.0], [1.0], alpha=-1.0)))
  expect_invalid(() => {
    ignore(@surrogate.fit([[1.0]], [1.0], [1.0], alpha=0.0 / 0.0))
  })
}

///|
test "streaming QR agrees with pivoted QR under replication, ridge and rank loss" {
  let small = [[0.0, 1.0], [2.0, 3.0], [4.0, -1.0], [1.0, 2.0]]
  let scores = [2.0, 3.0, -4.0, 0.0]
  let weights = [0.5, 2.0, 1.0, 0.0]
  for alpha in [0.0, 0.25] {
    let design = if alpha == 0.0 {
      small.map(r => [r[0], 2.0 * r[0]])
    } else {
      small
    }
    let expected = @surrogate.fit(design, scores, weights, alpha~)
    let large = Array::makei(8192, i => design[i % 4])
    let before = design.map(row => row.copy())
    let actual = @surrogate.fit(
      large,
      Array::makei(8192, i => scores[i % 4]),
      Array::makei(8192, i => weights[i % 4] / 2048.0),
      alpha~,
    )
    assert_eq(design, before)
    assert_close(actual.intercept, expected.intercept, 1.0e-9)
    assert_close(actual.weighted_r2, expected.weighted_r2, 1.0e-9)
    for j in 0..<2 {
      assert_close(actual.coefficients[j], expected.coefficients[j], 1.0e-9)
    }
  }
}
