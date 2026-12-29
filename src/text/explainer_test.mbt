///|
fn text_abs(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
fn text_close(
  actual : Double,
  expected : Double,
  tolerance : Double,
) -> Unit raise {
  assert_true(text_abs(actual - expected) <= tolerance)
}

///|
fn text_invalid(run : () -> Unit raise @lime.LimeError) -> Unit raise {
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
fn text_sigmoid(value : Double) -> Double {
  1.0 / (1.0 + @math.exp(-value))
}

///|
test "indexed string bow, non bow, positions and inverse removal" {
  let indexed = @text.IndexedString::new("aaa bbb aaa", bow=true)
  assert_eq(indexed.num_words(), 2)
  assert_eq(indexed.word(0), "aaa")
  assert_eq(indexed.word(1), "bbb")
  assert_eq(indexed.string_positions(0), [0, 8])
  assert_eq(indexed.word_spans(0), [("aaa", 0, 3), ("aaa", 8, 11)])
  assert_eq(indexed.positions_label(0), "aaa_0-8")
  assert_eq(indexed.inverse_removing([0]), " bbb ")
  assert_eq(indexed.inverse_removing([1]), "aaa  aaa")
  let positional = @text.IndexedString::new("aaa bbb aaa", bow=false)
  assert_eq(positional.num_words(), 3)
  assert_eq(positional.word(0), "aaa")
  assert_eq(positional.word(1), "bbb")
  assert_eq(positional.word(2), "aaa")
  assert_eq(positional.string_positions(0), [0])
  assert_eq(positional.string_positions(2), [8])
  assert_eq(positional.inverse_removing([0]), "UNKWORDZ bbb aaa")
  assert_eq(positional.inverse_removing([2]), "aaa bbb UNKWORDZ")
  let masked = @text.IndexedString::new(
    "aaa bbb aaa",
    bow=false,
    mask_string="MASK",
  )
  assert_eq(masked.inverse_removing([2]), "aaa bbb MASK")
  let custom = @text.IndexedString::new(
    "a,b,c",
    bow=true,
    tokenizer=Some(text => {
      text.split(",").map(part => part.to_owned()).collect()
    }),
  )
  assert_eq(custom.num_words(), 3)
  assert_eq(custom.word(0), "a")
  assert_eq(custom.word(2), "c")
  assert_eq(custom.inverse_removing([1]), "a,,c")
  text_invalid(() => {
    ignore(@text.IndexedString::new("abc", tokenizer=Some(_ => ["z"])))
  })
  text_invalid(() => ignore(indexed.word(9)))
  text_invalid(() => ignore(indexed.inverse_removing([9])))
}

///|
test "indexed characters" {
  let chars = @text.IndexedCharacters::new("aba", bow=true)
  assert_eq(chars.num_words(), 2)
  assert_eq(chars.word(0), "a")
  assert_eq(chars.word(1), "b")
  assert_eq(chars.string_positions(0), [0, 2])
  assert_eq(chars.inverse_removing([0]), "b")
  assert_eq(chars.inverse_removing([1]), "aa")
  let positional = @text.IndexedCharacters::new(
    "aba",
    bow=false,
    mask_string=Some("M"),
  )
  assert_eq(positional.num_words(), 3)
  assert_eq(positional.word(1), "b")
  assert_eq(positional.inverse_removing([1]), "aMa")
  assert_eq(positional.string_positions(2), [2])
  assert_eq(positional.positions_label(2), "a_2")
}

///|
test "text explainer bow duplicate linkage and highlights" {
  let explainer = @text.LimeTextExplainer::new(
    class_names=["neg", "pos"],
    bow=true,
    seed=7UL,
  )
  let captured : Array[Array[String]] = []
  let predict = fn(
    texts : Array[String],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !texts.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    captured.push(texts.copy())
    texts.map(text => {
      let mut count = 0
      for token in text.split(" ") {
        if token == "good" {
          count += 1
        }
      }
      let probability = text_sigmoid(0.5 + 0.7 * count.to_double())
      [1.0 - probability, probability]
    })
  }
  let exp = explainer.explain_instance(
    "good bad good",
    predict,
    labels=[1],
    num_features=3,
    num_samples=250,
  )
  assert_eq(exp.document_text(), "good bad good")
  assert_eq(exp.explanation.class_names, ["neg", "pos"])
  text_close(exp.explanation.predictions[1], text_sigmoid(0.5 + 1.4), 1.0e-12)
  assert_eq(exp.available_labels(), [1])
  let listed = exp.as_list(label=1)
  assert_eq(listed.length(), 2)
  assert_eq(listed[0].0, "good")
  assert_true(listed[0].1 > 0.0)
  let positional = exp.as_list(label=1, positions=true)
  assert_eq(positional[0].0, "good_0-9")
  let spans = exp.highlight_spans(label=1)
  let good_spans : Array[@text.TextHighlight] = []
  for span in spans {
    if span.text == "good" {
      good_spans.push(span)
    }
  }
  assert_eq(good_spans.length(), 2)
  assert_eq(good_spans[0].start, 0)
  assert_eq(good_spans[0].end, 4)
  assert_eq(good_spans[1].start, 9)
  assert_eq(good_spans[1].end, 13)
  let html = exp.highlight_html(label=1)
  assert_true(html.contains("<mark"))
  assert_true(html.contains("good"))
  assert_true(exp.to_json().contains("\"mode\":\"classification\""))
  for text in captured[0] {
    let mut count = 0
    for token in text.split(" ") {
      if token == "good" {
        count += 1
      }
    }
    assert_true(count == 0 || count == 2)
  }
}

///|
test "text explainer non bow masks single positions" {
  let explainer = @text.LimeTextExplainer::new(
    class_names=["neg", "pos"],
    bow=false,
    mask_string=Some("MASKED"),
    seed=8UL,
  )
  let captured : Array[Array[String]] = []
  let predict = fn(
    texts : Array[String],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !texts.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    captured.push(texts.copy())
    texts.map(text => {
      let mut count = 0
      for token in text.split(" ") {
        if token == "good" {
          count += 1
        }
      }
      let probability = text_sigmoid(0.5 + 0.7 * count.to_double())
      [1.0 - probability, probability]
    })
  }
  let exp = explainer.explain_instance(
    "good bad good",
    predict,
    labels=[1],
    num_features=3,
    num_samples=200,
  )
  assert_eq(exp.explanation.explanations[0].features.length(), 3)
  let positional = exp.as_list(label=1, positions=true)
  let labels = positional.map(pair => pair.0)
  assert_true(labels.contains("good_0"))
  assert_true(labels.contains("good_9"))
  let plain = exp.as_list(label=1)
  let mut good_count = 0
  for pair in plain {
    if pair.0 == "good" {
      good_count += 1
    }
  }
  assert_eq(good_count, 2)
  assert_eq(captured[0][0], "good bad good")
  for i in 1..<captured[0].length() {
    assert_true(captured[0][i].contains("MASKED"))
  }
}

///|
test "chinese tokens, character level, top labels and distance metrics" {
  let explainer = @text.LimeTextExplainer::new(
    class_names=["a", "b", "c"],
    seed=5UL,
  )
  let predict = fn(
    texts : Array[String],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !texts.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    texts.map(text => {
      let keyword = if text.contains("编程") { 2.0 } else { 0.0 }
      let first = if text.contains("我") { 0.5 } else { 0.0 }
      [0.1, first, keyword + 0.2]
    })
  }
  let exp = explainer.explain_instance(
    "我 爱 编程",
    predict,
    top_labels=2,
    num_features=3,
    num_samples=200,
  )
  assert_eq(exp.available_labels(), [2, 1])
  let listed = exp.as_list(label=2)
  assert_eq(listed[0].0, "编程")
  assert_true(listed[0].1 > 0.0)
  let spans = exp.highlight_spans(label=2)
  let mut keyword_start = -1
  let mut keyword_end = -1
  for span in spans {
    if span.text == "编程" {
      keyword_start = span.start
      keyword_end = span.end
    }
  }
  assert_eq(keyword_start, 4)
  assert_eq(keyword_end, 6)
  let metric_predict = fn(
    texts : Array[String],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !texts.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    texts.map(text => {
      let probability = text_sigmoid(
        if text.contains("编程") {
          1.0
        } else {
          0.0
        },
      )
      [1.0 - probability, probability]
    })
  }
  let binary = @text.LimeTextExplainer::new(
    class_names=["neg", "pos"],
    seed=6UL,
  )
  for
    metric in [
      @text.TextDistanceMetric::Cosine,
      @text.TextDistanceMetric::Euclidean,
      @text.TextDistanceMetric::Manhattan,
    ] {
    let metric_exp = binary.explain_instance(
      "我 爱 编程",
      metric_predict,
      labels=[1],
      num_features=2,
      num_samples=100,
      distance_metric=metric,
    )
    for feature in metric_exp.explanation.explanations[0].features {
      assert_true(feature.weight.is_finite())
    }
  }
  let char_explainer = @text.LimeTextExplainer::new(
    class_names=["neg", "pos"],
    char_level=true,
    seed=3UL,
  )
  let char_predict = fn(
    texts : Array[String],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !texts.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    texts.map(text => {
      let score = if text.contains("a") { 1.0 } else { 0.0 }
      let probability = text_sigmoid(score)
      [1.0 - probability, probability]
    })
  }
  let char_exp = char_explainer.explain_instance(
    "aba",
    char_predict,
    labels=[1],
    num_features=2,
    num_samples=150,
  )
  let char_list = char_exp.as_list(label=1)
  assert_eq(char_list.length(), 2)
  assert_eq(char_list[0].0, "a")
  let char_positions = char_exp.as_list(label=1, positions=true)
  assert_eq(char_positions[0].0, "a_0-2")
  let again = explainer.explain_instance(
    "我 爱 编程",
    predict,
    top_labels=2,
    num_features=3,
    num_samples=200,
  )
  text_close(
    again.explanation.explanations[0].intercept,
    exp.explanation.explanations[0].intercept,
    0.0,
  )
}

///|
test "text explainer validation and error propagation" {
  let explainer = @text.LimeTextExplainer::new(
    class_names=["neg", "pos"],
    seed=1UL,
  )
  let good_predict = fn(
    texts : Array[String],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !texts.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    texts.map(_ => [0.4, 0.6])
  }
  text_invalid(() => {
    ignore(
      explainer.explain_instance("", good_predict, labels=[1], num_samples=10),
    )
  })
  text_invalid(() => {
    ignore(
      explainer.explain_instance(
        "!!!",
        good_predict,
        labels=[1],
        num_samples=10,
      ),
    )
  })
  text_invalid(() => {
    ignore(
      explainer.explain_instance("a b", good_predict, labels=[1], num_samples=1),
    )
  })
  text_invalid(() => {
    ignore(
      explainer.explain_instance(
        "a b",
        good_predict,
        labels=[1],
        num_features=0,
        num_samples=10,
      ),
    )
  })
  text_invalid(() => {
    ignore(
      explainer.explain_instance(
        "a b",
        good_predict,
        labels=[3],
        num_samples=10,
      ),
    )
  })
  let wrong_class_names = @text.LimeTextExplainer::new(
    class_names=["only"],
    seed=1UL,
  )
  text_invalid(() => {
    ignore(
      wrong_class_names.explain_instance(
        "a b",
        good_predict,
        labels=[1],
        num_samples=10,
      ),
    )
  })
  text_invalid(() => {
    ignore(
      explainer.explain_instance(
        "a b",
        texts => texts.map(_ => [0.5]),
        labels=[1],
        num_samples=10,
      ),
    )
  })
  text_invalid(() => {
    ignore(
      explainer.explain_instance("a b", _ => [], labels=[1], num_samples=10),
    )
  })
  text_invalid(() => {
    ignore(
      explainer.explain_instance(
        "a b",
        texts => texts.map(_ => [0.0 / 0.0, 1.0]),
        labels=[1],
        num_samples=10,
      ),
    )
  })
  let failing = fn(
    _texts : Array[String],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    raise @lime.LimeError::PredictionFailed("boom")
  }
  let caught = try {
    ignore(
      explainer.explain_instance("a b", failing, labels=[1], num_samples=10),
    )
    None
  } catch {
    @lime.LimeError::PredictionFailed(message) => Some(message)
    _ => None
  }
  assert_true(caught is Some("boom"))
  text_invalid(() => ignore(@text.LimeTextExplainer::new(kernel_width=0.0)))
}

///|
test "text explanation svg export" {
  let explainer = @text.LimeTextExplainer::new(
    class_names=["neg", "pos"],
    seed=1UL,
  )
  let predict = fn(
    texts : Array[String],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !texts.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    texts.map(text => {
      let score = if text.contains("good") { 1.5 } else { -0.5 }
      let probability = text_sigmoid(score)
      [1.0 - probability, probability]
    })
  }
  let explanation = explainer.explain_instance(
    "good movie very good",
    predict,
    labels=[1],
    num_features=2,
    num_samples=120,
  )
  let svg = explanation.as_svg(label=1, width=480)
  assert_true(svg.contains("<svg"))
  assert_true(svg.contains("width=\"480\""))
  assert_true(svg.contains("</svg>"))
  assert_true(
    svg.contains("fill=\"#2e7d32\"") || svg.contains("fill=\"#c62828\""),
  )
  assert_true(svg.contains("pos"))
  let fallback = explanation.as_svg()
  assert_true(fallback.contains("width=\"640\""))
  text_invalid(() => ignore(explanation.as_svg(label=9)))
}

///|
test "unicode words, punctuation, supplementary offsets and preservation" {
  let words = @text.IndexedString::new("😀猫，猫！β_²。")
  assert_eq(words.num_words(), 2)
  assert_eq(words.word(1), "β_²")
  assert_eq(words.string_position(0), [1, 3])
  assert_eq(words.string_positions(0), [2, 4])
  assert_eq(words.inverse_removing([0]), "😀，！β_²。")
}

///|
test "regex split keeps delimiters and rejects zero-width matches" {
  let words = @text.IndexedString::new(
    "a-b||中文|a-b",
    split_expression=Some("[|]+"),
  )
  assert_eq(words.num_words(), 2)
  assert_eq(words.inverse_removing([0]), "||中文|")
  text_invalid(() => {
    ignore(@text.IndexedString::new("a", split_expression=Some("x*")))
  })
  text_invalid(() => {
    ignore(@text.IndexedString::new("a", split_expression=Some("[")))
  })
}

///|
// Adapted from LIME test_lime_text.py (BSD-2-Clause).
test "upstream word and character offsets, callable segmentation and reconstruction" {
  let words = @text.IndexedString::new("Please, take your time. Please")
  assert_eq(words.num_words(), 4)
  assert_eq(words.string_position(0), [0, 24])
  let chars = @text.IndexedCharacters::new("Please, take your time")
  assert_eq(chars.string_position(2), [2, 5, 11, 21])
  let pairs = @text.IndexedString::new(
    "aabbccddaa",
    tokenizer=Some(_ => ["aa", "bb", "cc", "dd", "aa"]),
  )
  assert_eq(pairs.string_position(0), [0, 8])
  let original = "This is a good movie. This, it is a great movie."
  let tokens = [
    "This", "is", "a", "good", "movie", "This", "it", "is", "a", "great", "movie",
    "", "",
  ]
  let index = @text.IndexedString::new(original, tokenizer=Some(_ => tokens))
  assert_eq(index.inverse_removing([]), original)
}

///|
test "custom split travels through the full text explainer and export" {
  let model = @text.LimeTextExplainer::new(split_expression=Some("[|]+"))
  let result = model.explain_instance(
    "a-b|猫|a-b",
    rows => {
      rows.map(row => if row.contains("a-b") { [0.1, 0.9] } else { [0.9, 0.1] })
    },
    num_samples=60,
  )
  assert_eq(result.indexed.string_position(0), [0, 6])
  let html = []
  result.save_to_file("text.html", (_, contents) => html.push(contents))
  assert_true(html[0].contains("<mark"))
  let unicode = @text.IndexedString::new(
    "猫，犬",
    split_expression=Some("\\W+"),
  )
  assert_eq(unicode.num_words(), 2)
}

///|
test "character spans preserve UTF16 offsets after emoji" {
  let chars = @text.IndexedCharacters::new("a😀a", bow=true)
  assert_eq(chars.raw_string(), "a😀a")
  assert_eq(chars.word_spans(0), [("a", 0, 1), ("a", 3, 4)])
}

///|
test "embedded highlights escape source markup and reject missing classes" {
  let model = @text.LimeTextExplainer::new(seed=8UL)
  let result = model.explain_instance(
    "<tag> 茶 & 咖啡",
    rows => {
      rows.map(row => if row.contains("茶") { [0.2, 0.8] } else { [0.7, 0.3] })
    },
    labels=[1],
    num_samples=96,
  )
  let html = result.highlight_fragment(label=1)
  assert_true(
    html.contains("&lt;") && html.contains("&gt;") && html.contains("&amp;"),
  )
  assert_true(!html.contains("<tag>"))
  assert_true(result.highlight_html(label=1).contains(html))
  text_invalid(() => ignore(result.highlight_fragment(label=9)))
}
