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
fn simple_data() -> Array[Array[Double]] {
  [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0], [4.0, 0.0]]
}

///|
test "quartile discretizer boundaries, names, stats and inverse" {
  let data = simple_data()
  let discretizer = @discretize.Discretizer::new(
    data,
    kind=@discretize.DiscretizerKind::Quartile,
    categorical_features=[1],
    feature_names=["x", "cat"],
    seed=7UL,
  )
  let boundaries = discretizer.bin_boundaries()
  assert_eq(boundaries[0], [1.0, 2.0, 3.0])
  assert_eq(boundaries[1], [])
  let names = discretizer.bin_names()
  assert_eq(names[0], [
    "x <= 1.00", "1.00 < x <= 2.00", "2.00 < x <= 3.00", "x > 3.00",
  ])
  assert_eq(names[1], [])
  assert_true(discretizer.is_continuous(0))
  assert_true(!discretizer.is_continuous(1))
  assert_eq(
    discretizer.feature_name_for_value(0, 2.0),
    Some("1.00 < x <= 2.00"),
  )
  assert_eq(discretizer.feature_name_for_value(1, 0.0), None)
  let row = discretizer.discretize_row([2.0, 1.0])
  assert_eq(row, [1.0, 1.0])
  assert_eq(discretizer.discretize_row([1.0, 0.0]), [0.0, 0.0])
  assert_eq(discretizer.discretize_row([3.5, 1.0]), [3.0, 1.0])
  let matrix = discretizer.discretize(data)
  assert_eq(matrix[0], [0.0, 0.0])
  assert_eq(matrix[4], [3.0, 0.0])
  let stats = discretizer.stats()
  assert_eq(stats.bins[0], [1.0, 2.0, 3.0])
  assert_eq(stats.mins[0], [0.0, 1.0, 2.0, 3.0])
  assert_eq(stats.maxs[0], [1.0, 2.0, 3.0, 4.0])
  assert_close(stats.means[0][0], 0.5, 1.0e-12)
  assert_close(stats.means[0][1], 2.0, 1.0e-12)
  assert_true(stats.stds[0][0] > 0.0)
  let rng = @random.Rng::new(11UL)
  let restored = discretizer.undiscretize_row_with_rng([1.0, 1.0], rng)
  assert_true(restored[0] >= 1.0 && restored[0] <= 2.0)
  assert_eq(restored[1], 1.0)
}

///|
test "decile discretizer has nine boundaries" {
  let data : Array[Array[Double]] = []
  for i in 0..<10 {
    data.push([(i + 1).to_double()])
  }
  let discretizer = @discretize.Discretizer::new(
    data,
    kind=@discretize.DiscretizerKind::Decile,
    feature_names=["x"],
  )
  let boundaries = discretizer.bin_boundaries()[0]
  assert_eq(boundaries.length(), 9)
  assert_close(boundaries[0], 1.9, 1.0e-9)
  assert_close(boundaries[8], 9.1, 1.0e-9)
  let names = discretizer.bin_names()[0]
  assert_eq(names.length(), 10)
  assert_eq(names[0], "x <= 1.90")
  assert_eq(names[9], "x > 9.10")
}

///|
test "entropy discretizer splits classes and falls back to median" {
  let data : Array[Array[Double]] = []
  let labels : Array[Int32] = []
  for i in 0..<10 {
    data.push([i.to_double()])
    labels.push(if i < 5 { 0 } else { 1 })
  }
  let discretizer = @discretize.Discretizer::new(
    data,
    kind=@discretize.DiscretizerKind::Entropy,
    feature_names=["x"],
    labels~,
  )
  let boundaries = discretizer.bin_boundaries()[0]
  assert_eq(boundaries, [4.5])
  assert_eq(discretizer.bin_names()[0], ["x <= 4.50", "x > 4.50"])
  assert_eq(discretizer.discretize_row([4.0])[0], 0.0)
  assert_eq(discretizer.discretize_row([5.0])[0], 1.0)
  let constant_labels : Array[Int32] = Array::make(10, 0)
  let fallback = @discretize.Discretizer::new(
    data,
    kind=@discretize.DiscretizerKind::Entropy,
    feature_names=["x"],
    labels=constant_labels,
  )
  assert_eq(fallback.bin_boundaries()[0], [4.5])
  expect_invalid(() => {
    ignore(
      @discretize.Discretizer::new(
        data,
        kind=@discretize.DiscretizerKind::Entropy,
        feature_names=["x"],
      ),
    )
  })
}

///|
test "stats discretizer uses supplied training statistics" {
  let data = simple_data()
  let stats : @discretize.TrainingStats = {
    means: [[0.5, 2.0, 4.0], []],
    stds: [[0.1, 0.2, 0.3], []],
    mins: [[0.0, 1.0, 3.0], []],
    maxs: [[1.0, 3.0, 5.0], []],
    feature_values: [[], [0.0, 1.0]],
    feature_frequencies: [[], [0.25, 0.75]],
    bins: [[1.0, 3.0], []],
  }
  let discretizer = @discretize.Discretizer::new(
    data,
    kind=@discretize.DiscretizerKind::Stats,
    categorical_features=[1],
    feature_names=["x", "cat"],
    stats=Some(stats),
    seed=3UL,
  )
  let boundaries = discretizer.bin_boundaries()
  assert_eq(boundaries[0], [1.0, 3.0])
  assert_eq(discretizer.bin_names()[0], [
    "x <= 1.00", "1.00 < x <= 3.00", "x > 3.00",
  ])
  assert_eq(discretizer.discretize_row([2.5, 1.0]), [1.0, 1.0])
  let exported = discretizer.stats()
  assert_eq(exported.means[0], [0.5, 2.0, 4.0])
  assert_eq(exported.mins[0], [0.0, 1.0, 3.0])
  let rng = @random.Rng::new(5UL)
  let restored = discretizer.undiscretize_row_with_rng([1.0, 0.0], rng)
  assert_true(restored[0] >= 1.0 && restored[0] <= 3.0)
  expect_invalid(() => {
    ignore(
      @discretize.Discretizer::new(
        data,
        kind=@discretize.DiscretizerKind::Stats,
        feature_names=["x", "cat"],
      ),
    )
  })
}

///|
test "discretizer validation errors are rejected" {
  let data = simple_data()
  expect_invalid(() => {
    ignore(@discretize.Discretizer::new([], feature_names=[]))
  })
  let ragged = simple_data()
  ragged[0] = [0.0]
  expect_invalid(() => {
    ignore(@discretize.Discretizer::new(ragged, feature_names=["x", "cat"]))
  })
  let nonfinite = simple_data()
  nonfinite[0] = [0.0 / 0.0, 0.0]
  expect_invalid(() => {
    ignore(@discretize.Discretizer::new(nonfinite, feature_names=["x", "cat"]))
  })
  expect_invalid(() => {
    ignore(@discretize.Discretizer::new(data, feature_names=["only"]))
  })
  expect_invalid(() => {
    ignore(
      @discretize.Discretizer::new(data, feature_names=["x", "cat"], categorical_features=[
        2,
      ]),
    )
  })
  expect_invalid(() => {
    ignore(
      @discretize.Discretizer::new(data, feature_names=["x", "cat"], categorical_features=[
        1, 1,
      ]),
    )
  })
  let discretizer = @discretize.Discretizer::new(data, feature_names=[
    "x", "cat",
  ])
  expect_invalid(() => ignore(discretizer.discretize_row([1.0])))
  expect_invalid(() => ignore(discretizer.discretize_row([0.0 / 0.0, 1.0])))
  let rng = @random.Rng::new(1UL)
  expect_invalid(() => {
    ignore(discretizer.undiscretize_row_with_rng([99.0, 0.0], rng))
  })
  expect_invalid(() => {
    ignore(discretizer.undiscretize_row_with_rng([0.5, 0.0], rng))
  })
  let bad_stats : @discretize.TrainingStats = {
    means: [[0.0, 0.0], []],
    stds: [[0.1, 0.1], []],
    mins: [[0.0, 0.0], []],
    maxs: [[1.0, 1.0], []],
    feature_values: [[], [-1.0, 1.0]],
    feature_frequencies: [[], [0.0, 0.0]],
    bins: [[1.0], []],
  }
  expect_invalid(() => {
    ignore(
      @discretize.Discretizer::new(
        data,
        kind=@discretize.DiscretizerKind::Stats,
        feature_names=["x", "cat"],
        stats=Some(bad_stats),
      ),
    )
  })
}

///|
test "seeded inverse bins recover original intervals and independent stats" {
  let stats = @discretize.TrainingStats::empty(2)
  stats.means[0].push(1.0)
  assert_true(stats.means[1].is_empty() && stats.stds[0].is_empty())
  let data = Array::makei(40, i => [i.to_double()])
  let d = @discretize.Discretizer::new(data, seed=71UL)
  let bins = d.discretize(data)
  let restored = d.undiscretize(bins)
  let replay = @discretize.Discretizer::new(data, seed=71UL)
  assert_eq(restored, replay.undiscretize(bins))
  assert_eq(
    restored[0],
    @discretize.Discretizer::new(data, seed=71UL).undiscretize_row(bins[0]),
  )
  assert_eq(d.discretize(restored), bins)
}
