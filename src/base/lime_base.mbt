///|
/// Proximity kernel transforming distances into sample weights. Mirrors the
/// callable `kernel_fn` accepted by `LimeBase`.
pub(all) enum Kernel {
  Gaussian(Double)
  Exponential(Double)
  /// Upstream tabular default: sqrt(exp(-(d / width)^2)).
  SqrtGaussian(Double)
  Custom((Double) -> Double)
}

///|
fn check_width(width : Double) -> Unit raise @lime.LimeError {
  guard width.is_finite() && width > 0.0 else {
    raise @lime.InvalidInput("kernel width must be finite and positive")
  }
}

///|
/// Evaluate the kernel at a distance. Distances and resulting weights must be
/// finite and non-negative; custom kernels are checked as well.
pub fn Kernel::weight(
  self : Kernel,
  distance : Double,
) -> Double raise @lime.LimeError {
  guard distance.is_finite() && distance >= 0.0 else {
    raise @lime.InvalidInput("distance must be finite and non-negative")
  }
  let value = match self {
    Gaussian(width) => {
      check_width(width)
      let ratio = distance / width
      @math.exp(-(ratio * ratio))
    }
    Exponential(width) => {
      check_width(width)
      @math.exp(-(distance / width))
    }
    SqrtGaussian(width) => {
      check_width(width)
      let ratio = distance / width
      @math.exp(-(ratio * ratio)).sqrt()
    }
    Custom(kernel) => kernel(distance)
  }
  guard value.is_finite() && value >= 0.0 else {
    raise @lime.InvalidInput("kernel weights must be finite and non-negative")
  }
  value
}

///|
fn kernel_weights(
  kernel : Kernel,
  distances : Array[Double],
) -> Array[Double] raise @lime.LimeError {
  let weights = Array::make(distances.length(), 0.0)
  let mut total = 0.0
  for i in 0..<distances.length() {
    let value = kernel.weight(distances[i])
    weights[i] = value
    total += value
  }
  guard total > 0.0 else {
    raise @lime.InvalidInput("kernel weights must have positive sum")
  }
  weights
}

///|
fn validate_matrix(
  matrix : Array[Array[Double]],
  what : String,
) -> (Int32, Int32) raise @lime.LimeError {
  guard !matrix.is_empty() else {
    raise @lime.InvalidInput("\{what} must not be empty")
  }
  let rows = matrix.length()
  let width = matrix[0].length()
  guard width > 0 else {
    raise @lime.InvalidInput("\{what} must have at least one column")
  }
  for row in matrix {
    guard row.length() == width else {
      raise @lime.InvalidInput("\{what} rows must have equal width")
    }
    for value in row {
      guard value.is_finite() else {
        raise @lime.InvalidInput("\{what} values must be finite")
      }
    }
  }
  (rows, width)
}

///|
fn validate_shared(
  neighborhood_data : Array[Array[Double]],
  neighborhood_labels : Array[Array[Double]],
  distances : Array[Double],
  num_features : Int32,
  feature_names : Array[String],
) -> (Int32, Int32, Int32) raise @lime.LimeError {
  let (rows, width) = validate_matrix(neighborhood_data, "neighborhood_data")
  let (label_rows, label_width) = validate_matrix(
    neighborhood_labels, "neighborhood_labels",
  )
  guard label_rows == rows else {
    raise @lime.InvalidInput("label rows must match neighborhood rows")
  }
  guard distances.length() == rows else {
    raise @lime.InvalidInput("distances length must match neighborhood rows")
  }
  for distance in distances {
    guard distance.is_finite() && distance >= 0.0 else {
      raise @lime.InvalidInput("distances must be finite and non-negative")
    }
  }
  guard num_features > 0 else {
    raise @lime.InvalidInput("num_features must be positive")
  }
  if !feature_names.is_empty() {
    guard feature_names.length() == width else {
      raise @lime.InvalidInput("feature_names length must match feature count")
    }
  }
  (rows, width, label_width)
}

///|
fn abs_double(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
fn build_subset(
  data : Array[Array[Double]],
  columns : Array[Int32],
) -> Array[Array[Double]] {
  let width = columns.length()
  data.map(row => {
    let out = Array::make(width, 0.0)
    for k in 0..<width {
      out[k] = row[columns[k]]
    }
    out
  })
}

///|
fn contains_index(indices : Array[Int32], value : Int32) -> Bool {
  for index in indices {
    if index == value {
      return true
    }
  }
  false
}

///|
/// Greedy forward selection, aligned with upstream `forward_selection`:
/// repeatedly add the feature maximizing weighted R² of a weighted ridge fit
/// with alpha = 0.
fn forward_selection(
  data : Array[Array[Double]],
  scores : Array[Double],
  weights : Array[Double],
  num_features : Int32,
) -> Array[Int32] raise @lime.LimeError {
  let width = data[0].length()
  let limit = if num_features < width { num_features } else { width }
  let used : Array[Int32] = []
  for _ in 0..<limit {
    let mut best_feature : Int32 = -1
    let mut best_score = 0.0
    for feature in 0..<width {
      if contains_index(used, feature) {
        continue
      }
      let columns = used.copy()
      columns.push(feature)
      let design = build_subset(data, columns)
      let fit = @surrogate.fit(design, scores, weights, alpha=0.0)
      if best_feature < 0 || fit.weighted_r2 > best_score {
        best_feature = feature
        best_score = fit.weighted_r2
      }
    }
    if best_feature >= 0 {
      used.push(best_feature)
    } else {
      break
    }
  }
  used
}

///|
/// Highest weighted coefficients, aligned with upstream dense
/// `highest_weights`: fit ridge (alpha = 0.01) on all features, rank by
/// `|coefficient_j * x0_j|`, and take the first `num_features`.
fn highest_weights_selection(
  data : Array[Array[Double]],
  scores : Array[Double],
  weights : Array[Double],
  num_features : Int32,
) -> Array[Int32] raise @lime.LimeError {
  let width = data[0].length()
  let fit = @surrogate.fit(data, scores, weights, alpha=0.01)
  let order = Array::makei(width, i => i)
  order.sort_by((left, right) => {
    let a = abs_double(fit.coefficients[left] * data[0][left])
    let b = abs_double(fit.coefficients[right] * data[0][right])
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
  let limit = if num_features < width { num_features } else { width }
  let result : Array[Int32] = []
  for i in 0..<limit {
    result.push(order[i])
  }
  result
}

///|
/// Lasso-path feature selection using the LARS-LASSO path
/// on centered weighted data. The support with at most `num_features` non-zero
/// coefficients at the smallest regularization level before exceeding the
/// limit is returned. This is a pure MoonBit replacement for sklearn's
/// `lars_path`; if no suitable support is found on the path, it falls back to
/// `highest_weights`.
fn lasso_path_selection(
  data : Array[Array[Double]],
  scores : Array[Double],
  weights : Array[Double],
  num_features : Int32,
) -> Array[Int32] raise @lime.LimeError {
  let rows = data.length()
  let width = data[0].length()
  let mut weight_sum = 0.0
  for weight in weights {
    weight_sum += weight
  }
  let x_mean = Array::make(width, 0.0)
  let mut y_mean = 0.0
  for i in 0..<rows {
    let weight = weights[i]
    for j in 0..<width {
      x_mean[j] += weight * data[i][j]
    }
    y_mean += weight * scores[i]
  }
  for j in 0..<width {
    x_mean[j] /= weight_sum
  }
  y_mean /= weight_sum
  let weighted_data = Array::makei(rows, i => {
    let sqrt_weight = weights[i].sqrt()
    let row = Array::make(width, 0.0)
    for j in 0..<width {
      row[j] = (data[i][j] - x_mean[j]) * sqrt_weight
    }
    row
  })
  let weighted_labels = Array::makei(rows, i => {
    (scores[i] - y_mean) * weights[i].sqrt()
  })
  let path = lars_path(
    weighted_data,
    weighted_labels,
    path_method=Lasso,
    fit_intercept=false,
    normalize=false,
  )
  let path_rows = path.coefficients.length()
  if path_rows <= 1 {
    return highest_weights_selection(data, scores, weights, num_features)
  }
  let mut chosen : Array[Int32] = []
  let mut found = false
  let mut index = path_rows - 1
  while index >= 1 {
    let row = path.coefficients[index]
    let support : Array[Int32] = []
    for j in 0..<width {
      if abs_double(row[j]) > 1.0e-10 {
        support.push(j)
      }
    }
    if support.length() <= num_features {
      chosen = support
      found = true
      break
    }
    index -= 1
  }
  if found && !chosen.is_empty() {
    chosen
  } else {
    highest_weights_selection(data, scores, weights, num_features)
  }
}

///|
fn select_features(
  data : Array[Array[Double]],
  scores : Array[Double],
  weights : Array[Double],
  num_features : Int32,
  strategy : @lime.FeatureSelection,
) -> Array[Int32] raise @lime.LimeError {
  match strategy {
    AllFeatures => Array::makei(data[0].length(), i => i)
    ForwardSelection => forward_selection(data, scores, weights, num_features)
    HighestWeights =>
      highest_weights_selection(data, scores, weights, num_features)
    LassoPath => lasso_path_selection(data, scores, weights, num_features)
    Auto => highest_weights_selection(data, scores, weights, num_features)
  }
}

///|
fn explain_column(
  data : Array[Array[Double]],
  column : Array[Double],
  weights : Array[Double],
  label : Int32,
  num_features : Int32,
  feature_names : Array[String],
  feature_selection : @lime.FeatureSelection,
  alpha : Double,
  model_regressor : ModelRegressor?,
) -> @lime.LabelExplanation raise @lime.LimeError {
  let resolved = feature_selection.resolve(num_features)
  let selected = select_features(data, column, weights, num_features, resolved)
  let subset = build_subset(data, selected)
  let fit = match model_regressor {
    Some(regressor) => regressor.fit(subset, column, weights)
    None => @surrogate.fit(subset, column, weights, alpha~)
  }
  guard fit.coefficients.length() == selected.length() else {
    raise @lime.InvalidInput(
      "model_regressor must return one coefficient per selected feature",
    )
  }
  guard fit.intercept.is_finite() && fit.weighted_r2.is_finite() else {
    raise @lime.InvalidInput("model_regressor output must be finite")
  }
  for coefficient in fit.coefficients {
    guard coefficient.is_finite() else {
      raise @lime.InvalidInput("model_regressor output must be finite")
    }
  }
  let mut local_score = fit.intercept
  for k in 0..<selected.length() {
    local_score += data[0][selected[k]] * fit.coefficients[k]
  }
  let features : Array[@lime.FeatureWeight] = []
  for k in 0..<selected.length() {
    let index = selected[k]
    let feature_label = if feature_names.is_empty() {
      "feature_\{index}"
    } else {
      feature_names[index]
    }
    features.push({ index, label: feature_label, weight: fit.coefficients[k], })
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
  let result : @lime.LabelExplanation = {
    label,
    features,
    intercept: fit.intercept,
    local_score,
    model_score: column[0],
    weighted_r2: fit.weighted_r2,
  }
  result
}

///|
/// Core `LimeBase.explain_instance_with_data` equivalent for one label.
///
/// `neighborhood_data[i]` is the interpretable representation of sample `i`
/// with row 0 being the original instance. `neighborhood_labels[i][label]` is
/// the model output for the requested label/column. Selection and fitting use
/// `feature_selection` (resolved with `Auto`) and a weighted ridge fit with
/// the supplied `alpha`; feature weights are sorted by decreasing absolute
/// weight. Distance kernels are configurable through `kernel`.
pub fn explain_instance_with_data(
  neighborhood_data : Array[Array[Double]],
  neighborhood_labels : Array[Array[Double]],
  distances : Array[Double],
  label : Int32,
  num_features : Int32,
  feature_names~ : Array[String] = [],
  kernel~ : Kernel = Gaussian(0.75),
  feature_selection~ : @lime.FeatureSelection = @lime.FeatureSelection::Auto,
  alpha~ : Double = 1.0,
  model_regressor~ : ModelRegressor? = None,
) -> @lime.LabelExplanation raise @lime.LimeError {
  let (rows, _, label_width) = validate_shared(
    neighborhood_data, neighborhood_labels, distances, num_features, feature_names,
  )
  guard label >= 0 && label < label_width else {
    raise @lime.InvalidInput("label index out of range")
  }
  guard alpha.is_finite() && alpha >= 0.0 else {
    raise @lime.InvalidInput("invalid alpha")
  }
  let weights = kernel_weights(kernel, distances)
  let column = Array::makei(rows, i => neighborhood_labels[i][label])
  explain_column(
    neighborhood_data, column, weights, label, num_features, feature_names, feature_selection,
    alpha, model_regressor,
  )
}

///|
/// Explain several labels at once, returning a `MultiExplanation` with
/// classification class names/probabilities or regression output. For
/// regression mode, `neighborhood_labels` must have one column and `labels`
/// must contain exactly that column (`[0]`).
pub fn explain_labels(
  neighborhood_data : Array[Array[Double]],
  neighborhood_labels : Array[Array[Double]],
  distances : Array[Double],
  labels : Array[Int32],
  num_features : Int32,
  mode~ : @lime.Mode = @lime.Mode::Classification,
  class_names~ : Array[String] = [],
  feature_names~ : Array[String] = [],
  kernel~ : Kernel = Gaussian(0.75),
  feature_selection~ : @lime.FeatureSelection = @lime.FeatureSelection::Auto,
  alpha~ : Double = 1.0,
  model_regressor~ : ModelRegressor? = None,
) -> @lime.MultiExplanation raise @lime.LimeError {
  let (rows, _, label_width) = validate_shared(
    neighborhood_data, neighborhood_labels, distances, num_features, feature_names,
  )
  guard !labels.is_empty() else {
    raise @lime.InvalidInput("labels must not be empty")
  }
  guard alpha.is_finite() && alpha >= 0.0 else {
    raise @lime.InvalidInput("invalid alpha")
  }
  match mode {
    Regression => {
      guard label_width == 1 else {
        raise @lime.InvalidInput("regression labels must have one column")
      }
      guard labels.length() == 1 else {
        raise @lime.InvalidInput(
          "regression explanation expects exactly one label",
        )
      }
    }
    Classification => ()
  }
  for label in labels {
    guard label >= 0 && label < label_width else {
      raise @lime.InvalidInput("label index out of range")
    }
  }
  let effective_names = if class_names.is_empty() {
    match mode {
      Regression => ["value"]
      Classification => Array::makei(label_width, i => "class_\{i}")
    }
  } else {
    class_names.copy()
  }
  guard effective_names.length() == label_width else {
    raise @lime.InvalidInput("class_names length must match label columns")
  }
  let weights = kernel_weights(kernel, distances)
  let explanations : Array[@lime.LabelExplanation] = []
  for label in labels {
    let column = Array::makei(rows, i => neighborhood_labels[i][label])
    explanations.push(
      explain_column(
        neighborhood_data, column, weights, label, num_features, feature_names, feature_selection,
        alpha, model_regressor,
      ),
    )
  }
  let result : @lime.MultiExplanation = {
    mode,
    class_names: effective_names,
    predictions: neighborhood_labels[0].copy(),
    explanations,
  }
  result
}

///|
/// Convenience regression entry: one-column labels, single explanation.
pub fn explain_regression(
  neighborhood_data : Array[Array[Double]],
  neighborhood_labels : Array[Array[Double]],
  distances : Array[Double],
  num_features : Int32,
  feature_names~ : Array[String] = [],
  kernel~ : Kernel = Gaussian(0.75),
  feature_selection~ : @lime.FeatureSelection = @lime.FeatureSelection::Auto,
  alpha~ : Double = 1.0,
  model_regressor~ : ModelRegressor? = None,
) -> @lime.MultiExplanation raise @lime.LimeError {
  explain_labels(
    neighborhood_data,
    neighborhood_labels,
    distances,
    [0],
    num_features,
    mode=@lime.Mode::Regression,
    feature_names~,
    kernel~,
    feature_selection~,
    alpha~,
    model_regressor~,
  )
}

///|
/// Select columns independently of fitting a surrogate. Weights are already
/// computed kernel weights; the first row represents the explained sample.
pub fn feature_selection(
  data : Array[Array[Double]],
  scores : Array[Double],
  weights : Array[Double],
  num_features : Int32,
  strategy~ : @lime.FeatureSelection = Auto,
) -> Array[Int32] raise @lime.LimeError {
  let (rows, width) = validate_matrix(data, "data")
  guard scores.length() == rows && weights.length() == rows && num_features > 0 else {
    raise @lime.InvalidInput("invalid feature count or row count")
  }
  let mut total = 0.0
  for i in 0..<rows {
    guard weights[i].is_finite() && weights[i] >= 0.0 && scores[i].is_finite() else {
      raise @lime.InvalidInput(
        "expected finite scores and nonnegative finite weights",
      )
    }
    total += weights[i]
  }
  guard total > 0.0 && total.is_finite() else {
    raise @lime.InvalidInput("invalid weight sum")
  }
  select_features(
    data,
    scores,
    weights,
    if num_features < width {
      num_features
    } else {
      width
    },
    strategy.resolve(num_features),
  )
}
