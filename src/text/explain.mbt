///|
/// Token masking. The caller supplies tokens so segmentation stays external.
///
/// Each token position is a binary interpretable feature: 1 keeps the token,
/// 0 deletes it. Row 0 keeps every token (the original text). Other rows draw
/// independent Bernoulli(0.5) masks using a deterministic SplitMix64 stream
/// seeded by `config.seed`; an all-deleted mask is allowed and predicts on the
/// empty string. Reconstructed text is the kept tokens joined by `separator`.
/// Distance is the fraction of deleted tokens, weighted by
/// exp(-(d / 0.75)^2); selection and fitting reuse `surrogate.fit`.
const TEXT_KEEP_PROB : Double = 0.5

///|
const TEXT_KERNEL_WIDTH : Double = 0.75

///|
fn abs_double(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
priv struct Rng {
  mut state : UInt64
}

///|
fn Rng::new(seed : UInt64) -> Rng {
  { state: seed, }
}

///|
fn Rng::next_u64(self : Rng) -> UInt64 {
  self.state += 0x9E3779B97F4A7C15UL
  let mut z = self.state
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL
  z ^ (z >> 31)
}

///|
fn Rng::next_double(self : Rng) -> Double {
  let bits = self.next_u64() >> 11
  bits.to_double() / 9007199254740992.0
}

///|
/// Join pre-tokenized words using separator. Return one scalar score per perturbed string.
pub fn explain(
  tokens : Array[String],
  predict : (Array[String]) -> Array[Double] raise @lime.LimeError,
  separator~ : String = "",
  config~ : @lime.Config = @lime.defaults(),
) -> @lime.Explanation raise @lime.LimeError {
  config.validate()
  let original_text = tokens.join(separator)
  guard !original_text.is_empty() else {
    raise @lime.InvalidInput("empty text")
  }
  let token_count = tokens.length()
  let rng = Rng::new(config.seed)
  let texts : Array[String] = []
  let design : Array[Array[Double]] = []
  texts.push(original_text)
  design.push(Array::make(token_count, 1.0))
  for _ in 1..<config.samples {
    let mask = Array::make(token_count, 0.0)
    let kept : Array[String] = []
    for j in 0..<token_count {
      if rng.next_double() < TEXT_KEEP_PROB {
        mask[j] = 1.0
        kept.push(tokens[j])
      }
    }
    design.push(mask)
    texts.push(kept.join(separator))
  }
  let scores = @lime.predict_batch(texts, predict)
  let model_score = scores[0]
  let weights = Array::make(config.samples, 0.0)
  let total = token_count.to_double()
  for i in 0..<config.samples {
    let mut kept_count = 0.0
    for j in 0..<token_count {
      kept_count += design[i][j]
    }
    let distance = (total - kept_count) / total
    let ratio = distance / TEXT_KERNEL_WIDTH
    weights[i] = @math.exp(-(ratio * ratio))
  }
  let initial = @surrogate.fit(design, scores, weights, alpha=1.0)
  let order = Array::makei(token_count, i => i)
  order.sort_by((left, right) => {
    let a = abs_double(initial.coefficients[left])
    let b = abs_double(initial.coefficients[right])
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
  let selected_count = if config.max_features < token_count {
    config.max_features
  } else {
    token_count
  }
  let selected : Array[Int32] = []
  for i in 0..<selected_count {
    selected.push(order[i])
  }
  let selected_design = Array::makei(config.samples, i => {
    let row = Array::make(selected_count, 0.0)
    for s in 0..<selected_count {
      row[s] = design[i][selected[s]]
    }
    row
  })
  let refit = @surrogate.fit(selected_design, scores, weights, alpha=1.0)
  let mut local_score = refit.intercept
  for s in 0..<selected_count {
    local_score += refit.coefficients[s]
  }
  let features : Array[@lime.FeatureWeight] = []
  for s in 0..<selected_count {
    let original_index = selected[s]
    features.push({
      index: original_index,
      label: tokens[original_index],
      weight: refit.coefficients[s],
    })
  }
  features.sort_by((left, right) => {
    let a = abs_double(left.weight)
    let b = abs_double(right.weight)
    if a > b {
      -1
    } else if a < b {
      1
    } else if left.index < right.index {
      -1
    } else if left.index > right.index {
      1
    } else {
      0
    }
  })
  let result : @lime.Explanation = {
    features,
    intercept: refit.intercept,
    model_score,
    local_score,
    weighted_r2: refit.weighted_r2,
  }
  result
}
