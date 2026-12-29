///|
pub(all) enum TextDistanceMetric {
  Cosine
  Euclidean
  Manhattan
}

///|
/// Full text explainer aligned with upstream `LimeTextExplainer`: binary
/// word/character presence features, perturbed by removing word ids, cosine
/// distances multiplied by 100, and the upstream default kernel width 25.
pub struct LimeTextExplainer {
  kernel_width : Double
  kernel : @base.Kernel
  class_names : Array[String]
  feature_selection : @lime.FeatureSelection
  bow : Bool
  mask_string : String
  char_level : Bool
  split_expression : String?
  tokenizer : ((String) -> Array[String])?
  seed : UInt64
}

///|
/// Configure text sampling. Choose a custom tokenizer or a delimiter pattern, never both.
pub fn LimeTextExplainer::new(
  kernel_width~ : Double = 25.0,
  kernel~ : @base.Kernel? = None,
  class_names~ : Array[String] = [],
  feature_selection~ : @lime.FeatureSelection = @lime.FeatureSelection::Auto,
  bow~ : Bool = true,
  mask_string~ : String? = None,
  char_level~ : Bool = false,
  split_expression~ : String? = None,
  tokenizer~ : ((String) -> Array[String])? = None,
  seed~ : UInt64 = 1UL,
) -> LimeTextExplainer raise @lime.LimeError {
  guard kernel_width.is_finite() && kernel_width > 0.0 else {
    raise @lime.LimeError::InvalidInput(
      "kernel_width must be finite and positive",
    )
  }
  if split_expression is Some(_) && (char_level || tokenizer is Some(_)) {
    raise @lime.InvalidInput(
      "split_expression requires word mode without tokenizer",
    )
  }
  let effective_kernel = match kernel {
    Some(value) => value
    None => @base.Kernel::SqrtGaussian(kernel_width)
  }
  let effective_mask = match mask_string {
    Some(value) => value
    None => if char_level { "\u0000" } else { "UNKWORDZ" }
  }
  {
    kernel_width,
    kernel: effective_kernel,
    class_names: class_names.copy(),
    feature_selection,
    bow,
    mask_string: effective_mask,
    char_level,
    split_expression,
    tokenizer,
    seed,
  }
}

///|
fn validate_text_predictions(
  predictions : Array[Array[Double]],
  expected_rows : Int32,
) -> Int32 raise @lime.LimeError {
  guard predictions.length() == expected_rows else {
    raise @lime.LimeError::InvalidInput(
      "expected one prediction row per perturbed text",
    )
  }
  let columns = predictions[0].length()
  guard columns > 0 else {
    raise @lime.LimeError::InvalidInput("prediction rows must not be empty")
  }
  for row in predictions {
    guard row.length() == columns else {
      raise @lime.LimeError::InvalidInput(
        "prediction rows must have equal width",
      )
    }
    for value in row {
      guard value.is_finite() else {
        raise @lime.LimeError::InvalidInput("prediction values must be finite")
      }
    }
  }
  columns
}

///|
fn choose_text_labels(
  predictions : Array[Array[Double]],
  labels : Array[Int32],
  top_labels : Int32,
) -> Array[Int32] raise @lime.LimeError {
  let columns = predictions[0].length()
  if top_labels > 0 {
    let order = Array::makei(columns, i => i)
    order.sort_by((left, right) => {
      let a = predictions[0][left]
      let b = predictions[0][right]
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
    let count = if top_labels < columns { top_labels } else { columns }
    let result : Array[Int32] = []
    for i in 0..<count {
      result.push(order[i])
    }
    result
  } else {
    guard !labels.is_empty() else {
      raise @lime.LimeError::InvalidInput("labels must not be empty")
    }
    for label in labels {
      guard label >= 0 && label < columns else {
        raise @lime.LimeError::InvalidInput("label index out of range")
      }
    }
    labels.copy()
  }
}

///|
fn text_distance_binary(
  left : Array[Double],
  right : Array[Double],
  metric : TextDistanceMetric,
) -> Double {
  match metric {
    Cosine => {
      let mut dot = 0.0
      let mut left_sq = 0.0
      let mut right_sq = 0.0
      for j in 0..<left.length() {
        dot += left[j] * right[j]
        left_sq += left[j] * left[j]
        right_sq += right[j] * right[j]
      }
      if left_sq <= 0.0 || right_sq <= 0.0 {
        if left_sq <= 0.0 && right_sq <= 0.0 {
          0.0
        } else {
          1.0
        }
      } else {
        let distance = 1.0 - dot / (left_sq.sqrt() * right_sq.sqrt())
        if distance < 0.0 {
          0.0
        } else {
          distance
        }
      }
    }
    Euclidean => {
      let mut sum = 0.0
      for j in 0..<left.length() {
        let delta = left[j] - right[j]
        sum += delta * delta
      }
      sum.sqrt()
    }
    Manhattan => {
      let mut sum = 0.0
      for j in 0..<left.length() {
        sum += abs_double(left[j] - right[j])
      }
      sum
    }
  }
}

///|
/// Perturb the document and predict one class score vector per text in input order.
pub fn LimeTextExplainer::explain_instance(
  self : LimeTextExplainer,
  text_instance : String,
  classifier_fn : (Array[String]) -> Array[Array[Double]] raise @lime.LimeError,
  labels~ : Array[Int32] = [1],
  top_labels~ : Int32 = 0,
  num_features~ : Int32 = 10,
  num_samples~ : Int32 = 5000,
  distance_metric~ : TextDistanceMetric = Cosine,
  model_regressor~ : @base.ModelRegressor? = None,
) -> TextExplanation raise @lime.LimeError {
  guard num_features > 0 else {
    raise @lime.LimeError::InvalidInput("num_features must be positive")
  }
  guard num_samples >= 2 else {
    raise @lime.LimeError::InvalidInput("num_samples must be at least 2")
  }
  let tokenizer_choice = if self.char_level {
    Some(tokenize_character_tokens)
  } else {
    self.tokenizer
  }
  let indexed = IndexedString::new(
    text_instance,
    bow=self.bow,
    mask_string=self.mask_string,
    tokenizer=tokenizer_choice,
    split_expression=self.split_expression,
  )
  let document_size = indexed.num_words()
  guard document_size > 0 else {
    raise @lime.LimeError::InvalidInput("text has no explainable tokens")
  }
  let rng = @random.Rng::new(self.seed)
  let data = Array::makei(num_samples, _ => Array::make(document_size, 1.0))
  let perturbed_texts : Array[String] = [indexed.raw_string()]
  for i in 1..<num_samples {
    let raw_size = 1 + (rng.next_double() * document_size.to_double()).to_int()
    let mut size = raw_size
    if size < 1 {
      size = 1
    }
    if size > document_size {
      size = document_size
    }
    let order = Array::makei(document_size, feature => feature)
    for k in 0..<size {
      let remaining = document_size - k
      let offset = (rng.next_double() * remaining.to_double()).to_int()
      let mut pick = if offset >= 0 && offset < remaining {
        k + offset
      } else {
        k
      }
      if pick >= document_size {
        pick = document_size - 1
      }
      let temporary = order[k]
      order[k] = order[pick]
      order[pick] = temporary
    }
    let inactive : Array[Int32] = []
    for k in 0..<size {
      let feature = order[k]
      inactive.push(feature)
      data[i][feature] = 0.0
    }
    perturbed_texts.push(indexed.inverse_removing(inactive))
  }
  let predictions = classifier_fn(perturbed_texts)
  let columns = validate_text_predictions(predictions, num_samples)
  let effective_names = if self.class_names.is_empty() {
    Array::makei(columns, i => i.to_string())
  } else {
    guard self.class_names.length() == columns else {
      raise @lime.LimeError::InvalidInput(
        "class_names length must match prediction columns",
      )
    }
    self.class_names.copy()
  }
  let chosen_labels = choose_text_labels(predictions, labels, top_labels)
  let distances = Array::make(num_samples, 0.0)
  for i in 0..<num_samples {
    distances[i] = 100.0 *
      text_distance_binary(data[i], data[0], distance_metric)
  }
  distances[0] = 0.0
  let feature_names : Array[String] = []
  for id in 0..<document_size {
    feature_names.push(indexed.word(id))
  }
  let explanation = @base.explain_labels(
    data,
    predictions,
    distances,
    chosen_labels,
    num_features,
    mode=@lime.Mode::Classification,
    class_names=effective_names,
    feature_names~,
    kernel=self.kernel,
    feature_selection=self.feature_selection,
    alpha=1.0,
    model_regressor~,
  )
  let result : TextExplanation = { explanation, indexed, }
  result
}
