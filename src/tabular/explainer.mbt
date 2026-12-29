///|
pub(all) enum DistanceMetric {
  Euclidean
  Manhattan
  Cosine
}

///|
pub(all) enum SamplingMethod {
  Gaussian
  Lhs
}

///|
/// Compact sparse row with sorted, unique indices and non-zero values.
pub(all) struct SparseRow {
  indices : Array[Int32]
  values : Array[Double]
}

///|
pub(all) struct SparseData {
  rows : Array[SparseRow]
  width : Int32
}

///|
fn sort_doubles(values : Array[Double]) -> Unit {
  values.sort_by((left, right) => {
    if left < right {
      -1
    } else if left > right {
      1
    } else {
      0
    }
  })
}

///|
fn is_integer_like(value : Double) -> Bool {
  value.is_finite() && value == @math.round(value)
}

///|
fn canonical_sparse_row(
  row : SparseRow,
  width : Int32,
) -> SparseRow raise @lime.LimeError {
  guard row.indices.length() == row.values.length() else {
    raise @lime.InvalidInput("sparse row indices and values length mismatch")
  }
  let pairs : Array[(Int32, Double)] = []
  for k in 0..<row.indices.length() {
    let index = row.indices[k]
    let value = row.values[k]
    guard index >= 0 && index < width else {
      raise @lime.InvalidInput("sparse row index out of range")
    }
    guard value.is_finite() else {
      raise @lime.InvalidInput("sparse row values must be finite")
    }
    if value != 0.0 {
      pairs.push((index, value))
    }
  }
  pairs.sort_by((left, right) => {
    if left.0 < right.0 {
      -1
    } else if left.0 > right.0 {
      1
    } else {
      0
    }
  })
  let indices : Array[Int32] = []
  let values : Array[Double] = []
  for pair in pairs {
    if !indices.is_empty() && indices[indices.length() - 1] == pair.0 {
      raise @lime.InvalidInput("duplicate sparse row index")
    }
    indices.push(pair.0)
    values.push(pair.1)
  }
  { indices, values, }
}

///|
fn value_frequencies(values : Array[Double]) -> (Array[Double], Array[Double]) {
  let sorted = values.copy()
  sort_doubles(sorted)
  let distinct : Array[Double] = []
  let counts : Array[Int32] = []
  for value in sorted {
    if distinct.is_empty() || value != distinct[distinct.length() - 1] {
      distinct.push(value)
      counts.push(1)
    } else {
      counts[counts.length() - 1] = counts[counts.length() - 1] + 1
    }
  }
  let total = values.length().to_double()
  let frequencies = counts.map(count => count.to_double() / total)
  (distinct, frequencies)
}

///|
fn validate_dense_matrix(
  data : Array[Array[Double]],
) -> (Int32, Int32) raise @lime.LimeError {
  guard !data.is_empty() else {
    raise @lime.InvalidInput("training data must not be empty")
  }
  let rows = data.length()
  let width = data[0].length()
  guard width > 0 else {
    raise @lime.InvalidInput("training data must have at least one column")
  }
  for row in data {
    guard row.length() == width else {
      raise @lime.InvalidInput("training data rows must have equal width")
    }
    for value in row {
      guard value.is_finite() else {
        raise @lime.InvalidInput("training data values must be finite")
      }
    }
  }
  (rows, width)
}

///|
fn column_means_stds(
  data : Array[Array[Double]],
  width : Int32,
) -> (Array[Double], Array[Double]) {
  let rows = data.length().to_double()
  let means = Array::make(width, 0.0)
  let stds = Array::make(width, 1.0)
  for feature in 0..<width {
    let mut sum = 0.0
    for i in 0..<data.length() {
      sum += data[i][feature]
    }
    means[feature] = sum / rows
  }
  for feature in 0..<width {
    let mean = means[feature]
    let mut square_sum = 0.0
    for i in 0..<data.length() {
      let delta = data[i][feature] - mean
      square_sum += delta * delta
    }
    let variance = square_sum / rows
    stds[feature] = if variance > 0.0 { variance.sqrt() } else { 1.0 }
  }
  (means, stds)
}

///|
fn validate_categorical_features(
  data : Array[Array[Double]],
  width : Int32,
  categorical_features : Array[Int32],
) -> Unit raise @lime.LimeError {
  let seen = Array::make(width, false)
  for feature in categorical_features {
    guard feature >= 0 && feature < width else {
      raise @lime.InvalidInput("categorical feature index out of range")
    }
    guard !seen[feature] else {
      raise @lime.InvalidInput("duplicate categorical feature index")
    }
    seen[feature] = true
    for row in data {
      guard is_integer_like(row[feature]) else {
        raise @lime.InvalidInput("categorical feature values must be integers")
      }
    }
  }
}

///|
fn LimeTabularExplainer::validate_data_row(
  self : LimeTabularExplainer,
  data_row : Array[Double],
) -> Unit raise @lime.LimeError {
  guard data_row.length() == self.width else {
    raise @lime.InvalidInput("data_row width must match training width")
  }
  for value in data_row {
    guard value.is_finite() else {
      raise @lime.InvalidInput("data_row values must be finite")
    }
  }
  for feature in self.model_categorical_features {
    let continuous = match self.discretizer {
      Some(disc) => disc.is_continuous(feature)
      None => false
    }
    if !continuous {
      guard is_integer_like(data_row[feature]) else {
        raise @lime.InvalidInput("categorical feature values must be integers")
      }
    }
  }
}

///|
/// Full tabular LIME explainer aligned with upstream `LimeTabularExplainer`.
pub struct LimeTabularExplainer {
  mode : @lime.Mode
  width : Int32
  feature_names : Array[String]
  model_categorical_features : Array[Int32]
  categorical_names : Map[Int32, Array[String]]
  discretizer : @discretize.Discretizer?
  feature_values : Array[Array[Double]]
  feature_frequencies : Array[Array[Double]]
  means : Array[Double]
  stds : Array[Double]
  kernel : @base.Kernel
  feature_selection : @lime.FeatureSelection
  class_names : Array[String]
  sample_around_instance : Bool
  seed : UInt64
  sparse_training : Bool
  upstream_sparse_scale : Bool
}

///|
/// Build a dense tabular explainer. If `training_data_stats` is supplied and
/// continuous discretization is enabled, the discretizer becomes an upstream
/// `StatsDiscretizer` using the supplied bins and per-bin statistics.
pub fn LimeTabularExplainer::new(
  training_data : Array[Array[Double]],
  mode~ : @lime.Mode = @lime.Mode::Classification,
  training_labels~ : Array[Int32] = [],
  feature_names~ : Array[String] = [],
  categorical_features~ : Array[Int32] = [],
  categorical_names~ : Map[Int32, Array[String]] = Map([]),
  kernel_width~ : Double? = None,
  kernel~ : @base.Kernel? = None,
  class_names~ : Array[String] = [],
  feature_selection~ : @lime.FeatureSelection = @lime.FeatureSelection::Auto,
  discretize_continuous~ : Bool = true,
  discretizer~ : @discretize.DiscretizerKind = @discretize.DiscretizerKind::Quartile,
  sample_around_instance~ : Bool = false,
  training_data_stats~ : @discretize.TrainingStats? = None,
  seed~ : UInt64 = 1UL,
) -> LimeTabularExplainer raise @lime.LimeError {
  let (rows, width) = validate_dense_matrix(training_data)
  let names = if feature_names.is_empty() {
    Array::makei(width, i => "feature_\{i}")
  } else {
    guard feature_names.length() == width else {
      raise @lime.InvalidInput("feature_names length must match feature count")
    }
    feature_names.copy()
  }
  validate_categorical_features(training_data, width, categorical_features)
  match training_data_stats {
    Some(stats) => @discretize.validate_training_stats(stats, width)
    None => ()
  }
  let mut fitted_discretizer : @discretize.Discretizer? = None
  if discretize_continuous {
    let actual_kind = match training_data_stats {
      Some(_) => @discretize.DiscretizerKind::Stats
      None => discretizer
    }
    let fitted = @discretize.Discretizer::new(
      training_data,
      kind=actual_kind,
      categorical_features~,
      feature_names=names,
      labels=training_labels,
      stats=training_data_stats,
      seed~,
    )
    fitted_discretizer = Some(fitted)
  }
  let model_categorical_features = match fitted_discretizer {
    Some(_) => Array::makei(width, i => i)
    None => categorical_features.copy()
  }
  let (raw_means, raw_stds) = column_means_stds(training_data, width)
  let means = raw_means.copy()
  let stds = raw_stds.copy()
  for feature in model_categorical_features {
    means[feature] = 0.0
    stds[feature] = 1.0
  }
  let feature_values = Array::makei(width, _ => Array::make(0, 0.0))
  let feature_frequencies = Array::makei(width, _ => Array::make(0, 0.0))
  let mut discretized_rows : Array[Array[Double]]? = None
  match fitted_discretizer {
    Some(disc) =>
      match training_data_stats {
        Some(_) => ()
        None => discretized_rows = Some(disc.discretize(training_data))
      }
    None => ()
  }
  for feature in model_categorical_features {
    match training_data_stats {
      Some(stats) => {
        let values = stats.feature_values[feature]
        let frequencies = stats.feature_frequencies[feature]
        guard !values.is_empty() && values.length() == frequencies.length() else {
          raise @lime.InvalidInput(
            "training stats missing feature values for feature \{feature}",
          )
        }
        let mut total = 0.0
        for frequency in frequencies {
          total += frequency
        }
        guard total > 0.0 else {
          raise @lime.InvalidInput(
            "training stats frequencies must have positive sum",
          )
        }
        feature_values[feature] = values.copy()
        feature_frequencies[feature] = frequencies.map(f => f / total)
      }
      None => {
        let column = Array::make(rows, 0.0)
        for i in 0..<rows {
          column[i] = match discretized_rows {
            Some(matrix) => matrix[i][feature]
            None => training_data[i][feature]
          }
        }
        let (values, frequencies) = value_frequencies(column)
        feature_values[feature] = values
        feature_frequencies[feature] = frequencies
      }
    }
  }
  let default_width = width.to_double().sqrt() * 0.75
  let effective_width = match kernel_width {
    Some(value) => {
      guard value.is_finite() && value > 0.0 else {
        raise @lime.InvalidInput("kernel_width must be finite and positive")
      }
      value
    }
    None => default_width
  }
  let effective_kernel = match kernel {
    Some(value) => value
    None => @base.Kernel::SqrtGaussian(effective_width)
  }
  {
    mode,
    width,
    feature_names: names,
    model_categorical_features,
    categorical_names,
    discretizer: fitted_discretizer,
    feature_values,
    feature_frequencies,
    means,
    stds,
    kernel: effective_kernel,
    feature_selection,
    class_names: class_names.copy(),
    sample_around_instance,
    seed,
    sparse_training: false,
    upstream_sparse_scale: false,
  }
}

///|
/// Build a sparse-training tabular explainer. Upstream skips continuous
/// discretization for sparse matrices; categorical features use sorted
/// training category frequencies (implicit missing entries count as category 0),
/// and supplied stats can provide categorical feature values/frequencies.
pub fn LimeTabularExplainer::new_sparse(
  training_data : SparseData,
  upstream_sparse_scale~ : Bool = false,
  mode~ : @lime.Mode = @lime.Mode::Classification,
  feature_names~ : Array[String] = [],
  categorical_features~ : Array[Int32] = [],
  categorical_names~ : Map[Int32, Array[String]] = Map([]),
  kernel_width~ : Double? = None,
  kernel~ : @base.Kernel? = None,
  class_names~ : Array[String] = [],
  feature_selection~ : @lime.FeatureSelection = @lime.FeatureSelection::Auto,
  sample_around_instance~ : Bool = false,
  training_data_stats~ : @discretize.TrainingStats? = None,
  seed~ : UInt64 = 1UL,
) -> LimeTabularExplainer raise @lime.LimeError {
  let width = training_data.width
  guard width > 0 else {
    raise @lime.InvalidInput("training data must have at least one column")
  }
  guard !training_data.rows.is_empty() else {
    raise @lime.InvalidInput("training data must not be empty")
  }
  let names = if feature_names.is_empty() {
    Array::makei(width, i => "feature_\{i}")
  } else {
    guard feature_names.length() == width else {
      raise @lime.InvalidInput("feature_names length must match feature count")
    }
    feature_names.copy()
  }
  let rows_count = training_data.rows.length()
  let cleaned_rows : Array[SparseRow] = []
  for row in training_data.rows {
    cleaned_rows.push(canonical_sparse_row(row, width))
  }
  let categorical_mask = Array::make(width, false)
  for feature in categorical_features {
    guard feature >= 0 && feature < width else {
      raise @lime.InvalidInput("categorical feature index out of range")
    }
    guard !categorical_mask[feature] else {
      raise @lime.InvalidInput("duplicate categorical feature index")
    }
    categorical_mask[feature] = true
  }
  for clean in cleaned_rows {
    for k in 0..<clean.indices.length() {
      let feature = clean.indices[k]
      if categorical_mask[feature] {
        guard is_integer_like(clean.values[k]) else {
          raise @lime.InvalidInput(
            "categorical feature values must be integers",
          )
        }
      }
    }
  }
  match training_data_stats {
    Some(stats) => @discretize.validate_training_stats(stats, width)
    None => ()
  }
  let sums = Array::make(width, 0.0)
  let counts = Array::make(width, 0)
  for clean in cleaned_rows {
    for k in 0..<clean.indices.length() {
      let feature = clean.indices[k]
      let value = clean.values[k]
      sums[feature] += value
      counts[feature] += 1
    }
  }
  let row_count_float = rows_count.to_double()
  let means = Array::make(width, 0.0)
  let stds = Array::make(width, 1.0)
  for feature in 0..<width {
    means[feature] = sums[feature] / row_count_float
  }
  let sse = Array::make(width, 0.0)
  for clean in cleaned_rows {
    for k in 0..<clean.indices.length() {
      let feature = clean.indices[k]
      let delta = clean.values[k] - means[feature]
      sse[feature] += delta * delta
    }
  }
  for feature in 0..<width {
    let missing = (rows_count - counts[feature]).to_double()
    sse[feature] += missing * means[feature] * means[feature]
    let variance = sse[feature] / row_count_float
    stds[feature] = if variance > 0.0 { variance.sqrt() } else { 1.0 }
  }
  let feature_values = Array::makei(width, _ => Array::make(0, 0.0))
  let feature_frequencies = Array::makei(width, _ => Array::make(0, 0.0))
  for feature in categorical_features {
    match training_data_stats {
      Some(stats) => {
        let values = stats.feature_values[feature]
        let frequencies = stats.feature_frequencies[feature]
        guard !values.is_empty() && values.length() == frequencies.length() else {
          raise @lime.InvalidInput(
            "training stats missing feature values for feature \{feature}",
          )
        }
        let mut total = 0.0
        for frequency in frequencies {
          total += frequency
        }
        guard total > 0.0 else {
          raise @lime.InvalidInput(
            "training stats frequencies must have positive sum",
          )
        }
        feature_values[feature] = values.copy()
        feature_frequencies[feature] = frequencies.map(f => f / total)
      }
      None => {
        let column = Array::make(rows_count, 0.0)
        for row_index in 0..<rows_count {
          let clean = cleaned_rows[row_index]
          let mut low = 0
          let mut high = clean.indices.length()
          while low < high {
            let middle = (low + high) / 2
            if clean.indices[middle] < feature {
              low = middle + 1
            } else {
              high = middle
            }
          }
          if low < clean.indices.length() && clean.indices[low] == feature {
            column[row_index] = clean.values[low]
          }
        }
        let (values, frequencies) = value_frequencies(column)
        feature_values[feature] = values
        feature_frequencies[feature] = frequencies
      }
    }
    means[feature] = 0.0
    stds[feature] = 1.0
  }
  let default_width = width.to_double().sqrt() * 0.75
  let effective_width = match kernel_width {
    Some(value) => {
      guard value.is_finite() && value > 0.0 else {
        raise @lime.InvalidInput("kernel_width must be finite and positive")
      }
      value
    }
    None => default_width
  }
  let effective_kernel = match kernel {
    Some(value) => value
    None => @base.Kernel::SqrtGaussian(effective_width)
  }
  {
    mode,
    width,
    feature_names: names,
    model_categorical_features: categorical_features.copy(),
    categorical_names: categorical_names.copy(),
    discretizer: None,
    feature_values,
    feature_frequencies,
    means,
    stds,
    kernel: effective_kernel,
    feature_selection,
    class_names: class_names.copy(),
    sample_around_instance,
    seed,
    sparse_training: true,
    upstream_sparse_scale,
  }
}

///|
fn LimeTabularExplainer::data_inverse(
  self : LimeTabularExplainer,
  data_row : Array[Double],
  num_samples : Int32,
  sampling_method : SamplingMethod,
  rng : @random.Rng,
) -> (Array[Array[Double]], Array[Array[Double]]) raise @lime.LimeError {
  match self.discretizer {
    Some(disc) => {
      let first_row = disc.discretize_row(data_row)
      let data = Array::makei(num_samples, _ => Array::make(self.width, 0.0))
      let inverse = Array::makei(num_samples, _ => Array::make(self.width, 0.0))
      for feature in 0..<self.width {
        let values = self.feature_values[feature]
        let frequencies = self.feature_frequencies[feature]
        guard !values.is_empty() else {
          raise @lime.InvalidInput(
            "missing feature values for feature \{feature}",
          )
        }
        for i in 0..<num_samples {
          let sampled = rng.weighted_choice(values, frequencies)
          inverse[i][feature] = sampled
          data[i][feature] = if sampled == first_row[feature] {
            1.0
          } else {
            0.0
          }
        }
        data[0][feature] = 1.0
        inverse[0][feature] = data_row[feature]
      }
      for i in 1..<num_samples {
        inverse[i] = disc.undiscretize_row_with_rng(inverse[i], rng)
      }
      (data, inverse)
    }
    None => {
      let data = Array::makei(num_samples, _ => Array::make(self.width, 0.0))
      match sampling_method {
        Gaussian =>
          for i in 0..<num_samples {
            for feature in 0..<self.width {
              let z = rng.next_normal()
              let center = if self.sample_around_instance {
                data_row[feature]
              } else {
                self.means[feature]
              }
              data[i][feature] = z * self.stds[feature] + center
            }
          }
        Lhs => {
          let z = rng.lhs_standard_normal(num_samples, self.width)
          for i in 0..<num_samples {
            for feature in 0..<self.width {
              let center = if self.sample_around_instance {
                data_row[feature]
              } else {
                self.means[feature]
              }
              data[i][feature] = z[i][feature] * self.stds[feature] + center
            }
          }
        }
      }
      for feature in 0..<self.width {
        data[0][feature] = data_row[feature]
      }
      let inverse = Array::makei(num_samples, i => data[i].copy())
      for feature in self.model_categorical_features {
        let values = self.feature_values[feature]
        let frequencies = self.feature_frequencies[feature]
        guard !values.is_empty() else {
          raise @lime.InvalidInput(
            "missing feature values for feature \{feature}",
          )
        }
        for i in 0..<num_samples {
          let sampled = rng.weighted_choice(values, frequencies)
          inverse[i][feature] = sampled
          data[i][feature] = if sampled == data_row[feature] {
            1.0
          } else {
            0.0
          }
        }
        data[0][feature] = 1.0
        inverse[0][feature] = data_row[feature]
      }
      for feature in 0..<self.width {
        inverse[0][feature] = data_row[feature]
      }
      (data, inverse)
    }
  }
}

///|
fn LimeTabularExplainer::scale_rows(
  self : LimeTabularExplainer,
  data : Array[Array[Double]],
) -> Array[Array[Double]] {
  // data_inverse owns these rows. The callback receives independent inverse rows.
  for row in data {
    for feature in 0..<self.width {
      row[feature] = (row[feature] - self.means[feature]) / self.stds[feature]
    }
  }
  data
}

///|
fn point_distance(
  left : Array[Double],
  right : Array[Double],
  metric : DistanceMetric,
) -> Double {
  match metric {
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
        let similarity = dot / (left_sq.sqrt() * right_sq.sqrt())
        let distance = 1.0 - similarity
        if distance < 0.0 {
          0.0
        } else {
          distance
        }
      }
    }
  }
}

///|
fn compute_distances(
  scaled : Array[Array[Double]],
  metric : DistanceMetric,
) -> Array[Double] {
  let base = scaled[0]
  let distances = Array::make(scaled.length(), 0.0)
  for i in 0..<scaled.length() {
    distances[i] = point_distance(scaled[i], base, metric)
  }
  distances[0] = 0.0
  distances
}

///|
fn validate_predictions(
  predictions : Array[Array[Double]],
  expected_rows : Int32,
) -> Int32 raise @lime.LimeError {
  guard predictions.length() == expected_rows else {
    raise @lime.InvalidInput("expected one prediction row per sample")
  }
  let columns = predictions[0].length()
  guard columns > 0 else {
    raise @lime.InvalidInput("prediction rows must not be empty")
  }
  for row in predictions {
    guard row.length() == columns else {
      raise @lime.InvalidInput("prediction rows must have equal width")
    }
    for value in row {
      guard value.is_finite() else {
        raise @lime.InvalidInput("prediction values must be finite")
      }
    }
  }
  columns
}

///|
fn LimeTabularExplainer::effective_class_names(
  self : LimeTabularExplainer,
  columns : Int32,
) -> Array[String] raise @lime.LimeError {
  match self.mode {
    @lime.Mode::Regression => {
      guard columns == 1 else {
        raise @lime.InvalidInput(
          "regression model must return one value per row",
        )
      }
      if self.class_names.is_empty() {
        ["value"]
      } else {
        guard self.class_names.length() == 1 else {
          raise @lime.InvalidInput("regression class_names must have length 1")
        }
        self.class_names.copy()
      }
    }
    @lime.Mode::Classification =>
      if self.class_names.is_empty() {
        Array::makei(columns, i => i.to_string())
      } else {
        guard self.class_names.length() == columns else {
          raise @lime.InvalidInput(
            "class_names length must match prediction columns",
          )
        }
        self.class_names.copy()
      }
  }
}

///|
fn LimeTabularExplainer::choose_labels(
  self : LimeTabularExplainer,
  predictions : Array[Array[Double]],
  labels : Array[Int32],
  top_labels : Int32,
) -> Array[Int32] raise @lime.LimeError {
  match self.mode {
    @lime.Mode::Regression => [0]
    @lime.Mode::Classification => {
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
          raise @lime.InvalidInput("labels must not be empty")
        }
        for label in labels {
          guard label >= 0 && label < columns else {
            raise @lime.InvalidInput("label index out of range")
          }
        }
        labels.copy()
      }
    }
  }
}

///|
fn LimeTabularExplainer::categorical_label(
  self : LimeTabularExplainer,
  feature : Int32,
  value : Double,
) -> String {
  let index = value.to_int()
  let display = match self.categorical_names.get(feature) {
    Some(names) =>
      if index >= 0 && index < names.length() {
        names[index]
      } else {
        "\{index}"
      }
    None => "\{index}"
  }
  "\{self.feature_names[feature]}=\{display}"
}

///|
fn LimeTabularExplainer::explanation_feature_names(
  self : LimeTabularExplainer,
  data_row : Array[Double],
) -> Array[String] {
  let names = self.feature_names.copy()
  for feature in self.model_categorical_features {
    let handled = match self.discretizer {
      Some(disc) =>
        if disc.is_continuous(feature) {
          match disc.feature_name_for_value(feature, data_row[feature]) {
            Some(name) => {
              names[feature] = name
              true
            }
            None => false
          }
        } else {
          false
        }
      None => false
    }
    if !handled {
      names[feature] = self.categorical_label(feature, data_row[feature])
    }
  }
  names
}

///|
fn LimeTabularExplainer::build_explanation(
  self : LimeTabularExplainer,
  scaled : Array[Array[Double]],
  predictions : Array[Array[Double]],
  distances : Array[Double],
  labels : Array[Int32],
  top_labels : Int32,
  num_features : Int32,
  explanation_names : Array[String],
  original_indices : Array[Int32]?,
  model_regressor : @base.ModelRegressor?,
) -> @lime.MultiExplanation raise @lime.LimeError {
  let columns = validate_predictions(predictions, scaled.length())
  let chosen_labels = self.choose_labels(predictions, labels, top_labels)
  let class_names = self.effective_class_names(columns)
  let result = @base.explain_labels(
    scaled,
    predictions,
    distances,
    chosen_labels,
    num_features,
    mode=self.mode,
    class_names~,
    feature_names=explanation_names,
    kernel=self.kernel,
    feature_selection=self.feature_selection,
    alpha=1.0,
    model_regressor~,
  )
  match original_indices {
    Some(indices) =>
      result.map_features((index, label) => (indices[index], label))
    None => result
  }
}

///|
fn LimeTabularExplainer::constant_explanation(
  self : LimeTabularExplainer,
  predictions : Array[Array[Double]],
  expected_rows : Int32,
  labels : Array[Int32],
  top_labels : Int32,
) -> @lime.MultiExplanation raise @lime.LimeError {
  let columns = validate_predictions(predictions, expected_rows)
  let chosen = self.choose_labels(predictions, labels, top_labels)
  let class_names = self.effective_class_names(columns)
  let explanations : Array[@lime.LabelExplanation] = []
  for label in chosen {
    let mut total = 0.0
    for row in predictions {
      total += row[label]
    }
    let mean = total / expected_rows.to_double()
    let mut sse = 0.0
    let mut sst = 0.0
    for row in predictions {
      let value = row[label]
      let delta = value - mean
      sse += delta * delta
      sst += delta * delta
    }
    let weighted_r2 = if sst <= 0.0 { 1.0 } else { 1.0 - sse / sst }
    let explanation : @lime.LabelExplanation = {
      label,
      features: [],
      intercept: mean,
      local_score: mean,
      model_score: predictions[0][label],
      weighted_r2,
    }
    explanations.push(explanation)
  }
  let result : @lime.MultiExplanation = {
    mode: self.mode,
    class_names,
    predictions: predictions[0].copy(),
    explanations,
  }
  result
}

///|
/// Dense-instance explanation. Classification callbacks return one probability
/// row per perturbed sample; regression callbacks may return a one-column
/// matrix (or use `explain_regression`).
pub fn LimeTabularExplainer::explain_instance(
  self : LimeTabularExplainer,
  data_row : Array[Double],
  predict_proba : (Array[Array[Double]]) -> Array[Array[Double]] raise @lime.LimeError,
  labels~ : Array[Int32] = [1],
  top_labels~ : Int32 = 0,
  num_features~ : Int32 = 10,
  num_samples~ : Int32 = 5000,
  distance_metric~ : DistanceMetric = Euclidean,
  sampling_method~ : SamplingMethod = Gaussian,
  model_regressor~ : @base.ModelRegressor? = None,
) -> @lime.MultiExplanation raise @lime.LimeError {
  self.validate_data_row(data_row)
  guard num_features > 0 else {
    raise @lime.InvalidInput("num_features must be positive")
  }
  guard num_samples >= 2 else {
    raise @lime.InvalidInput("num_samples must be at least 2")
  }
  let rng = @random.Rng::new(self.seed)
  let (data, inverse) = self.data_inverse(
    data_row, num_samples, sampling_method, rng,
  )
  let scaled = self.scale_rows(data)
  let distances = compute_distances(scaled, distance_metric)
  let predictions = predict_proba(inverse)
  let names = self.explanation_feature_names(data_row)
  self.build_explanation(
    scaled,
    predictions,
    distances,
    labels,
    top_labels,
    num_features,
    names,
    None,
    model_regressor,
  )
}

///|
/// Regression convenience entry. The callback receives a batch of dense rows
/// and returns one finite score per row.
pub fn LimeTabularExplainer::explain_regression(
  self : LimeTabularExplainer,
  data_row : Array[Double],
  predict : (Array[Array[Double]]) -> Array[Double] raise @lime.LimeError,
  num_features~ : Int32 = 10,
  num_samples~ : Int32 = 5000,
  distance_metric~ : DistanceMetric = Euclidean,
  sampling_method~ : SamplingMethod = Gaussian,
  model_regressor~ : @base.ModelRegressor? = None,
) -> @lime.MultiExplanation raise @lime.LimeError {
  let is_regression = match self.mode {
    @lime.Mode::Regression => true
    @lime.Mode::Classification => false
  }
  guard is_regression else {
    raise @lime.InvalidInput(
      "explain_regression requires an explainer in regression mode",
    )
  }
  let wrapped = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    let scores = predict(rows)
    guard scores.length() == rows.length() else {
      raise @lime.InvalidInput("expected one score per row")
    }
    let matrix : Array[Array[Double]] = []
    for score in scores {
      matrix.push([score])
    }
    matrix
  }
  self.explain_instance(
    data_row,
    wrapped,
    labels=[0],
    num_features~,
    num_samples~,
    distance_metric~,
    sampling_method~,
    model_regressor~,
  )
}

///|
fn sparse_feature_contains(features : Array[Int32], feature : Int32) -> Bool {
  for value in features {
    if value == feature {
      return true
    }
  }
  false
}

///|
fn sparse_value_for(clean : SparseRow, feature : Int32) -> Double {
  let mut low = 0
  let mut high = clean.indices.length()
  while low < high {
    let middle = (low + high) / 2
    if clean.indices[middle] < feature {
      low = middle + 1
    } else {
      high = middle
    }
  }
  if low < clean.indices.length() && clean.indices[low] == feature {
    clean.values[low]
  } else {
    0.0
  }
}

///|
/// Sparse-instance explanation. Sparse paths do not use continuous
/// discretization; continuous features only perturb non-zero sparse entries,
/// while categorical features always participate (implicit missing entries are
/// category 0) using their training category frequencies.
pub fn LimeTabularExplainer::explain_instance_sparse(
  self : LimeTabularExplainer,
  data_row : SparseRow,
  predict_proba : (Array[Array[Double]]) -> Array[Array[Double]] raise @lime.LimeError,
  labels~ : Array[Int32] = [1],
  top_labels~ : Int32 = 0,
  num_features~ : Int32 = 10,
  num_samples~ : Int32 = 5000,
  distance_metric~ : DistanceMetric = Euclidean,
  sampling_method~ : SamplingMethod = Gaussian,
  model_regressor~ : @base.ModelRegressor? = None,
) -> @lime.MultiExplanation raise @lime.LimeError {
  self.explain_sparse_batch(
    data_row,
    batch => {
      let rows = batch.rows.map(row => {
        let dense = Array::make(batch.width, 0.0)
        for j in 0..<row.indices.length() {
          dense[row.indices[j]] = row.values[j]
        }
        dense
      })
      predict_proba(rows)
    },
    labels~,
    top_labels~,
    num_features~,
    num_samples~,
    distance_metric~,
    sampling_method~,
    model_regressor~,
  )
}

///|
/// Keep prediction batches sparse. Only active columns are allocated per sample.
pub fn LimeTabularExplainer::explain_sparse_batch(
  self : LimeTabularExplainer,
  data_row : SparseRow,
  predict_proba : (SparseData) -> Array[Array[Double]] raise @lime.LimeError,
  labels~ : Array[Int32] = [1],
  top_labels~ : Int32 = 0,
  num_features~ : Int32 = 10,
  num_samples~ : Int32 = 5000,
  distance_metric~ : DistanceMetric = Euclidean,
  sampling_method~ : SamplingMethod = Gaussian,
  model_regressor~ : @base.ModelRegressor? = None,
) -> @lime.MultiExplanation raise @lime.LimeError {
  guard self.discretizer is None else {
    raise @lime.InvalidInput(
      "sparse instances are not supported when discretization is enabled",
    )
  }
  guard num_features > 0 else {
    raise @lime.InvalidInput("num_features must be positive")
  }
  guard num_samples >= 2 else {
    raise @lime.InvalidInput("num_samples must be at least 2")
  }
  let clean = canonical_sparse_row(data_row, self.width)
  let active : Array[Int32] = clean.indices.copy()
  for feature in self.model_categorical_features {
    if !sparse_feature_contains(active, feature) {
      active.push(feature)
    }
  }
  active.sort_by((left, right) => {
    if left < right {
      -1
    } else if left > right {
      1
    } else {
      0
    }
  })
  let active_count = active.length()
  let rng = @random.Rng::new(self.seed)
  if active_count == 0 {
    let rows = Array::makei(num_samples, _ => SparseRow::{
      indices: [],
      values: [],
    })
    let predictions = predict_proba({ rows, width: self.width, })
    return self.constant_explanation(
      predictions, num_samples, labels, top_labels,
    )
  }
  let categorical_mask = Array::make(self.width, false)
  for feature in self.model_categorical_features {
    categorical_mask[feature] = true
  }
  let instance_values = Array::make(active_count, 0.0)
  for k in 0..<active_count {
    let feature = active[k]
    let value = sparse_value_for(clean, feature)
    if categorical_mask[feature] {
      guard is_integer_like(value) else {
        raise @lime.InvalidInput("categorical feature values must be integers")
      }
    }
    instance_values[k] = value
  }
  let continuous_positions : Array[Int32] = []
  for k in 0..<active_count {
    if !categorical_mask[active[k]] {
      continuous_positions.push(k)
    }
  }
  let continuous_count = continuous_positions.length()
  let z = if continuous_count == 0 {
    Array::makei(num_samples, _ => Array::make(0, 0.0))
  } else {
    match sampling_method {
      Gaussian => {
        let values = Array::makei(num_samples, _ => {
          Array::make(continuous_count, 0.0)
        })
        for i in 0..<num_samples {
          for k in 0..<continuous_count {
            values[i][k] = rng.next_normal()
          }
        }
        values
      }
      Lhs => rng.lhs_standard_normal(num_samples, continuous_count)
    }
  }
  let inverse = Array::makei(num_samples, _ => Array::make(active_count, 0.0))
  let scaled = Array::makei(num_samples, _ => Array::make(active_count, 0.0))
  for ci in 0..<continuous_count {
    let k = continuous_positions[ci]
    let feature = active[k]
    let instance_value = instance_values[k]
    for i in 0..<num_samples {
      let center = if self.sample_around_instance {
        instance_value
      } else {
        self.means[feature]
      }
      let raw = z[i][ci] * self.stds[feature] + center
      inverse[i][k] = raw
      scaled[i][k] = if self.upstream_sparse_scale {
        raw * self.stds[feature]
      } else {
        (raw - self.means[feature]) / self.stds[feature]
      }
    }
    inverse[0][k] = instance_value
    scaled[0][k] = if self.upstream_sparse_scale {
      instance_value * self.stds[feature]
    } else {
      (instance_value - self.means[feature]) / self.stds[feature]
    }
  }
  for k in 0..<active_count {
    let feature = active[k]
    if !categorical_mask[feature] {
      continue
    }
    let values = self.feature_values[feature]
    let frequencies = self.feature_frequencies[feature]
    guard !values.is_empty() else {
      raise @lime.InvalidInput("missing feature values for feature \{feature}")
    }
    let instance_value = instance_values[k]
    for i in 0..<num_samples {
      let sampled = rng.weighted_choice(values, frequencies)
      inverse[i][k] = sampled
      scaled[i][k] = if sampled == instance_value { 1.0 } else { 0.0 }
    }
    inverse[0][k] = instance_value
    scaled[0][k] = 1.0
  }
  let distances = compute_distances(scaled, distance_metric)
  let rows : Array[SparseRow] = inverse.map(row => {
    let indices = []
    let values = []
    for k in 0..<active_count {
      if row[k] != 0.0 {
        indices.push(active[k])
        values.push(row[k])
      }
    }
    { indices, values, }
  })
  let predictions = predict_proba({ rows, width: self.width, })
  let names : Array[String] = []
  for k in 0..<active_count {
    let feature = active[k]
    if categorical_mask[feature] {
      names.push(self.categorical_label(feature, instance_values[k]))
    } else {
      names.push(self.feature_names[feature])
    }
  }
  self.build_explanation(
    scaled,
    predictions,
    distances,
    labels,
    top_labels,
    num_features,
    names,
    Some(active),
    model_regressor,
  )
}

///|
/// Sparse-instance regression convenience entry.
pub fn LimeTabularExplainer::explain_regression_sparse(
  self : LimeTabularExplainer,
  data_row : SparseRow,
  predict : (Array[Array[Double]]) -> Array[Double] raise @lime.LimeError,
  num_features~ : Int32 = 10,
  num_samples~ : Int32 = 5000,
  distance_metric~ : DistanceMetric = Euclidean,
  sampling_method~ : SamplingMethod = Gaussian,
  model_regressor~ : @base.ModelRegressor? = None,
) -> @lime.MultiExplanation raise @lime.LimeError {
  let is_regression = match self.mode {
    @lime.Mode::Regression => true
    @lime.Mode::Classification => false
  }
  guard is_regression else {
    raise @lime.InvalidInput(
      "explain_regression_sparse requires an explainer in regression mode",
    )
  }
  let wrapped = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    let scores = predict(rows)
    guard scores.length() == rows.length() else {
      raise @lime.InvalidInput("expected one score per row")
    }
    let matrix : Array[Array[Double]] = []
    for score in scores {
      matrix.push([score])
    }
    matrix
  }
  self.explain_instance_sparse(
    data_row,
    wrapped,
    labels=[0],
    num_features~,
    num_samples~,
    distance_metric~,
    sampling_method~,
    model_regressor~,
  )
}

///|
/// Sparse prediction callback for scalar targets.
pub fn LimeTabularExplainer::explain_sparse_batch_regression(
  self : LimeTabularExplainer,
  data_row : SparseRow,
  predict : (SparseData) -> Array[Double] raise @lime.LimeError,
  num_features~ : Int32 = 10,
  num_samples~ : Int32 = 5000,
  distance_metric~ : DistanceMetric = Euclidean,
  sampling_method~ : SamplingMethod = Gaussian,
  model_regressor~ : @base.ModelRegressor? = None,
) -> @lime.MultiExplanation raise @lime.LimeError {
  let is_regression = match self.mode {
    @lime.Mode::Regression => true
    @lime.Mode::Classification => false
  }
  guard is_regression else {
    raise @lime.InvalidInput(
      "explain_sparse_batch_regression requires an explainer in regression mode",
    )
  }
  let wrapped = fn(
    rows : SparseData,
  ) -> Array[Array[Double]] raise @lime.LimeError {
    let scores = predict(rows)
    guard scores.length() == rows.rows.length() else {
      raise @lime.InvalidInput("expected one score per row")
    }
    let matrix : Array[Array[Double]] = []
    for score in scores {
      matrix.push([score])
    }
    matrix
  }
  self.explain_sparse_batch(
    data_row,
    wrapped,
    labels=[0],
    num_features~,
    num_samples~,
    distance_metric~,
    sampling_method~,
    model_regressor~,
  )
}
