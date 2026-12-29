///|
test "trained review model and explanations agree on opposing terms" {
  let score = train_sentiment()
  assert_true(score("精彩") > 0.5 && score("拖沓") < 0.5)
  assert_eq(score("未知"), 0.5)
  let review = review_result()
  let spans = review.highlight_spans(label=1)
  assert_true(spans.any(s => s.text == "精彩" && s.weight > 0.0))
  assert_true(spans.any(s => s.text == "拖沓" && s.weight < 0.0))
  let fragment = review.highlight_fragment(label=1)
  assert_true(fragment.contains("<mark") && !fragment.contains("<html"))
}

///|
test "warm score depends positively on red and negatively on blue" {
  let result = colors()
  let (_, mask) = result.get_image_and_mask(
    0,
    positive_only=false,
    negative_only=false,
    num_features=4,
  )
  for i in 0..<64 {
    assert_eq(mask.data[i], if i % 8 < 4 { 1 } else { -1 })
  }
}

///|
test "one standalone report contains all three explanations" {
  let html = report()
  assert_eq(html.split("<!doctype").count(), 2)
  assert_eq(html.split("<svg").count(), 5)
  assert_true(
    html.contains("花瓣长") &&
    html.contains("拖沓") &&
    html.contains("SLIC"),
  )
  assert_true(!html.contains("<script") && !html.contains("<html>"))
}
