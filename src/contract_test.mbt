///|
test "one score per input, in order" {
  let scores = @moonlime.predict_batch([1, 2], xs => xs.map(x => x.to_double()))
  assert_eq(scores, [1.0, 2.0])
}

///|
test "mismatched prediction count is rejected" {
  let rejected = try {
    ignore(@moonlime.predict_batch(["a"], _ => []))
    false
  } catch {
    @moonlime.InvalidInput(_) => true
    _ => false
  }
  assert_true(rejected)
}
