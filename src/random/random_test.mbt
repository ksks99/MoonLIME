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
test "seeded rng is deterministic" {
  let a = @random.Rng::new(42UL)
  let b = @random.Rng::new(42UL)
  for _ in 0..<5 {
    assert_eq(a.next_u64(), b.next_u64())
  }
  let first = @random.Rng::new(42UL).next_double()
  assert_close(first, 0.7415648787718233, 1.0e-15)
}

///|
test "normal cdf and ppf are consistent" {
  assert_close(@random.normal_ppf(0.5), 0.0, 1.0e-12)
  assert_close(@random.normal_ppf(0.975), 1.959963984540054, 1.0e-6)
  assert_close(@random.normal_cdf(0.0), 0.5, 1.0e-12)
  assert_close(@random.normal_cdf(1.959963984540054), 0.975, 2.0e-4)
  assert_close(@random.normal_cdf(-1.959963984540054), 0.025, 2.0e-4)
}

///|
test "shuffle returns a permutation" {
  let rng = @random.Rng::new(7UL)
  let perm = rng.shuffle_indices(8)
  assert_eq(perm.length(), 8)
  let sorted = perm.copy()
  sorted.sort()
  assert_eq(sorted, [0, 1, 2, 3, 4, 5, 6, 7])
}

///|
test "truncated normal stays in bounds" {
  let rng = @random.Rng::new(3UL)
  for _ in 0..<100 {
    let value = rng.truncated_normal(0.0, 1.0, -0.5, 0.5)
    assert_true(value >= -0.5 && value <= 0.5)
  }
  assert_eq(rng.truncated_normal(0.0, 1.0, 1.0, 1.0), 1.0)
}

///|
test "weighted choice and lhs" {
  let rng = @random.Rng::new(11UL)
  let picked = rng.weighted_choice([1.0, 2.0, 3.0], [0.0, 0.0, 1.0])
  assert_eq(picked, 3.0)
  let lhs = @random.Rng::new(11UL).lhs_standard_normal(20, 3)
  assert_eq(lhs.length(), 20)
  for row in lhs {
    assert_eq(row.length(), 3)
    for value in row {
      assert_true(value.is_finite())
    }
  }
  let lhs2 = @random.Rng::new(11UL).lhs_standard_normal(20, 3)
  assert_eq(lhs, lhs2)
}

///|
test "rng and lhs statistical sanity" {
  let rng = @random.Rng::new(123UL)
  let count = 5000
  let mut sum = 0.0
  let mut min_value = 1.0
  let mut max_value = 0.0
  for _ in 0..<count {
    let value = rng.next_double()
    sum += value
    if value < min_value {
      min_value = value
    }
    if value > max_value {
      max_value = value
    }
    assert_true(value >= 0.0 && value < 1.0)
  }
  assert_true(abs_double(sum / count.to_double() - 0.5) < 0.05)
  assert_true(min_value < 0.01 && max_value > 0.99)
  let normal_rng = @random.Rng::new(456UL)
  let mut normal_sum = 0.0
  let mut square_sum = 0.0
  for _ in 0..<2000 {
    let value = normal_rng.next_normal()
    normal_sum += value
    square_sum += value * value
  }
  assert_true(abs_double(normal_sum / 2000.0) < 0.15)
  assert_true(abs_double(square_sum / 2000.0 - 1.0) < 0.15)
  let lhs = @random.Rng::new(789UL).lhs_standard_normal(200, 2)
  let mut col_sum = 0.0
  for row in lhs {
    col_sum += row[0]
  }
  assert_true(abs_double(col_sum / 200.0) < 0.25)
  for p in [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99] {
    let quantile = @random.normal_ppf(p)
    assert_true(abs_double(@random.normal_cdf(quantile) - p) < 1.0e-3)
  }
}
