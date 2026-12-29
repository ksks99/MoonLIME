///|
/// Discretization strategies mirroring upstream `discretize.py`.
pub(all) enum DiscretizerKind {
  Quartile
  Decile
  Entropy
  Stats
}

///|
/// Per-feature training statistics matching the upstream `data_stats` keys:
/// per-bin means/stds/mins/maxs, categorical or discretized feature values and
/// frequencies, and optional discretization boundary bins.
pub(all) struct TrainingStats {
  means : Array[Array[Double]]
  stds : Array[Array[Double]]
  mins : Array[Array[Double]]
  maxs : Array[Array[Double]]
  feature_values : Array[Array[Double]]
  feature_frequencies : Array[Array[Double]]
  bins : Array[Array[Double]]
}

///|
/// Allocate independent empty statistics arrays for each of the requested columns.
pub fn TrainingStats::empty(width : Int32) -> TrainingStats {
  let make = () => Array::makei(width, _ => Array::make(0, 0.0))
  {
    means: make(),
    stds: make(),
    mins: make(),
    maxs: make(),
    feature_values: make(),
    feature_frequencies: make(),
    bins: make(),
  }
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
fn format_2f(value : Double) -> String {
  let rounded = @math.round(value * 100.0)
  let negative = rounded < 0.0
  let magnitude = if negative { -rounded } else { rounded }
  let whole = @math.floor(magnitude / 100.0)
  let fraction = @math.round(magnitude - whole * 100.0)
  let whole_int = whole.to_int()
  let fraction_int = fraction.to_int()
  let fraction_text = if fraction_int < 10 {
    "0\{fraction_int}"
  } else {
    "\{fraction_int}"
  }
  let sign = if negative { "-" } else { "" }
  "\{sign}\{whole_int}.\{fraction_text}"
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
fn unique_sorted(values : Array[Double]) -> Array[Double] {
  let sorted = values.copy()
  sort_doubles(sorted)
  let result : Array[Double] = []
  for value in sorted {
    if result.is_empty() || value != result[result.length() - 1] {
      result.push(value)
    }
  }
  result
}

///|
fn percentile(sorted : Array[Double], q : Double) -> Double {
  let length = sorted.length()
  if length == 1 {
    return sorted[0]
  }
  let position = q / 100.0 * (length - 1).to_double()
  let low_value = @math.floor(position)
  let high_value = @math.ceil(position)
  let mut low = low_value.to_int()
  let mut high = high_value.to_int()
  if low < 0 {
    low = 0
  }
  if low >= length {
    low = length - 1
  }
  if high < 0 {
    high = 0
  }
  if high >= length {
    high = length - 1
  }
  let fraction = position - low_value
  sorted[low] + fraction * (sorted[high] - sorted[low])
}

///|
fn column_values(data : Array[Array[Double]], feature : Int32) -> Array[Double] {
  let result = Array::make(data.length(), 0.0)
  for i in 0..<data.length() {
    result[i] = data[i][feature]
  }
  result
}

///|
fn quantile_boundaries(
  column : Array[Double],
  percentiles : Array[Double],
) -> Array[Double] {
  let sorted = column.copy()
  sort_doubles(sorted)
  let raw : Array[Double] = []
  for q in percentiles {
    raw.push(percentile(sorted, q))
  }
  unique_sorted(raw)
}

///|
fn entropy_of_counts(counts : Array[Int32], total : Int32) -> Double {
  if total <= 0 {
    return 0.0
  }
  let total_float = total.to_double()
  let ln2 = @math.ln(2.0)
  let mut entropy = 0.0
  for count in counts {
    if count > 0 {
      let probability = count.to_double() / total_float
      entropy -= probability * (@math.ln(probability) / ln2)
    }
  }
  entropy
}

///|
fn entropy_split(
  pairs : Array[(Double, Int32)],
  start : Int32,
  end : Int32,
  depth : Int32,
  class_count : Int32,
  thresholds : Array[Double],
) -> Unit {
  if depth >= 3 || end - start <= 1 {
    return
  }
  let total = end - start
  let right_counts = Array::make(class_count, 0)
  for i in start..<end {
    let cls = pairs[i].1
    right_counts[cls] = right_counts[cls] + 1
  }
  let parent_entropy = entropy_of_counts(right_counts, total)
  if parent_entropy <= 1.0e-15 {
    return
  }
  let left_counts = Array::make(class_count, 0)
  let mut best_gain = 0.0
  let mut best_split = -1
  let mut best_threshold = 0.0
  let mut index = start
  while index < end {
    let value = pairs[index].0
    let mut run_end = index
    while run_end < end && pairs[run_end].0 == value {
      let cls = pairs[run_end].1
      left_counts[cls] = left_counts[cls] + 1
      right_counts[cls] = right_counts[cls] - 1
      run_end += 1
    }
    if run_end == end {
      break
    }
    let left_n = run_end - start
    let right_n = end - run_end
    let left_entropy = entropy_of_counts(left_counts, left_n)
    let right_entropy = entropy_of_counts(right_counts, right_n)
    let weighted = (
        left_n.to_double() * left_entropy + right_n.to_double() * right_entropy
      ) /
      total.to_double()
    let gain = parent_entropy - weighted
    if gain > best_gain + 1.0e-12 {
      best_gain = gain
      best_split = run_end
      best_threshold = (value + pairs[run_end].0) / 2.0
    }
    index = run_end
  }
  if best_split < 0 {
    return
  }
  thresholds.push(best_threshold)
  entropy_split(pairs, start, best_split, depth + 1, class_count, thresholds)
  entropy_split(pairs, best_split, end, depth + 1, class_count, thresholds)
}

///|
fn entropy_boundaries(
  column : Array[Double],
  labels : Array[Int32],
) -> Array[Double] {
  let length = column.length()
  let classes : Array[Int32] = []
  for label in labels {
    let mut found = false
    for existing in classes {
      if existing == label {
        found = true
      }
    }
    if !found {
      classes.push(label)
    }
  }
  let pairs : Array[(Double, Int32)] = Array::make(length, (0.0, 0))
  for i in 0..<length {
    let mut class_index = 0
    for c in 0..<classes.length() {
      if classes[c] == labels[i] {
        class_index = c
      }
    }
    pairs[i] = (column[i], class_index)
  }
  pairs.sort_by((left, right) => {
    if left.0 < right.0 {
      -1
    } else if left.0 > right.0 {
      1
    } else if left.1 < right.1 {
      -1
    } else if left.1 > right.1 {
      1
    } else {
      0
    }
  })
  let thresholds : Array[Double] = []
  entropy_split(pairs, 0, length, 0, classes.length(), thresholds)
  if thresholds.is_empty() {
    let sorted = column.copy()
    sort_doubles(sorted)
    [percentile(sorted, 50.0)]
  } else {
    unique_sorted(thresholds)
  }
}

///|
fn count_boundaries_less(boundaries : Array[Double], value : Double) -> Int32 {
  let mut index = 0
  for boundary in boundaries {
    if boundary < value {
      index += 1
    } else {
      break
    }
  }
  index
}

///|
/// Check the supplied per-column distributions and bin statistics before sampling.
pub fn validate_training_stats(
  stats : TrainingStats,
  width : Int32,
) -> Unit raise @lime.LimeError {
  guard stats.means.length() == width &&
    stats.stds.length() == width &&
    stats.mins.length() == width &&
    stats.maxs.length() == width &&
    stats.feature_values.length() == width &&
    stats.feature_frequencies.length() == width &&
    stats.bins.length() == width else {
    raise @lime.InvalidInput("training stats arrays must match feature count")
  }
  for feature in 0..<width {
    let values = stats.feature_values[feature]
    let frequencies = stats.feature_frequencies[feature]
    guard values.length() == frequencies.length() else {
      raise @lime.InvalidInput(
        "training stats feature_values and feature_frequencies length mismatch",
      )
    }
    if !values.is_empty() {
      let mut total = 0.0
      for i in 0..<values.length() {
        guard values[i].is_finite() else {
          raise @lime.InvalidInput("training stats values must be finite")
        }
        guard frequencies[i].is_finite() && frequencies[i] >= 0.0 else {
          raise @lime.InvalidInput(
            "training stats frequencies must be finite and non-negative",
          )
        }
        total += frequencies[i]
      }
      guard total > 0.0 else {
        raise @lime.InvalidInput(
          "training stats frequencies must have positive sum",
        )
      }
    }
    let means = stats.means[feature]
    let stds = stats.stds[feature]
    let mins = stats.mins[feature]
    let maxs = stats.maxs[feature]
    if !means.is_empty() ||
      !stds.is_empty() ||
      !mins.is_empty() ||
      !maxs.is_empty() {
      guard means.length() == stds.length() &&
        means.length() == mins.length() &&
        means.length() == maxs.length() &&
        means.length() > 0 else {
        raise @lime.InvalidInput(
          "training stats per-bin arrays must have equal non-zero length",
        )
      }
      for i in 0..<means.length() {
        guard means[i].is_finite() &&
          stds[i].is_finite() &&
          mins[i].is_finite() &&
          maxs[i].is_finite() else {
          raise @lime.InvalidInput("training stats values must be finite")
        }
        guard stds[i] > 0.0 else {
          raise @lime.InvalidInput("training stats stds must be positive")
        }
        guard maxs[i] >= mins[i] else {
          raise @lime.InvalidInput("training stats mins must not exceed maxs")
        }
      }
    }
    for boundary in stats.bins[feature] {
      guard boundary.is_finite() else {
        raise @lime.InvalidInput("training stats bins must be finite")
      }
    }
  }
}

///|
/// Fitted discretizer storing boundaries, bin names, and per-bin statistics.
pub struct Discretizer {
  width : Int32
  continuous : Array[Bool]
  boundaries : Array[Array[Double]]
  names : Array[Array[String]]
  means : Array[Array[Double]]
  stds : Array[Array[Double]]
  mins : Array[Array[Double]]
  maxs : Array[Array[Double]]
  rng : @random.Rng
}

///|
/// Build a discretizer from training data. `Entropy` requires classification
/// labels; `Stats` requires supplied `TrainingStats` with non-empty `bins` for
/// every continuous feature.
pub fn Discretizer::new(
  data : Array[Array[Double]],
  kind~ : DiscretizerKind = Quartile,
  categorical_features~ : Array[Int32] = [],
  feature_names~ : Array[String] = [],
  labels~ : Array[Int32] = [],
  stats~ : TrainingStats? = None,
  seed~ : UInt64 = 1UL,
) -> Discretizer raise @lime.LimeError {
  guard !data.is_empty() else {
    raise @lime.InvalidInput("training data must not be empty")
  }
  let width = data[0].length()
  let rows = data.length()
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
  let names = if feature_names.is_empty() {
    Array::makei(width, i => "feature_\{i}")
  } else {
    guard feature_names.length() == width else {
      raise @lime.InvalidInput("feature_names length must match feature count")
    }
    feature_names.copy()
  }
  let continuous = Array::make(width, true)
  for feature in categorical_features {
    guard feature >= 0 && feature < width else {
      raise @lime.InvalidInput("categorical feature index out of range")
    }
    guard continuous[feature] else {
      raise @lime.InvalidInput("duplicate categorical feature index")
    }
    continuous[feature] = false
  }
  let is_stats = match kind {
    Stats => true
    _ => false
  }
  let is_entropy = match kind {
    Entropy => true
    _ => false
  }
  if is_stats || stats is Some(_) {
    match stats {
      Some(value) => validate_training_stats(value, width)
      None =>
        if is_stats {
          raise @lime.InvalidInput("Stats discretizer requires training stats")
        }
    }
  }
  if is_entropy {
    guard labels.length() == rows else {
      raise @lime.InvalidInput(
        "Entropy discretizer requires one label per training row",
      )
    }
  } else if !labels.is_empty() {
    guard labels.length() == rows else {
      raise @lime.InvalidInput("labels length must match training rows")
    }
  }
  let boundaries_all = Array::makei(width, _ => Array::make(0, 0.0))
  let names_all = Array::makei(width, _ => Array::make(0, ""))
  let means_all = Array::makei(width, _ => Array::make(0, 0.0))
  let stds_all = Array::makei(width, _ => Array::make(0, 0.0))
  let mins_all = Array::makei(width, _ => Array::make(0, 0.0))
  let maxs_all = Array::makei(width, _ => Array::make(0, 0.0))
  for feature in 0..<width {
    if !continuous[feature] {
      continue
    }
    let column = column_values(data, feature)
    let raw_bins = match kind {
      Quartile => quantile_boundaries(column, [25.0, 50.0, 75.0])
      Decile =>
        quantile_boundaries(column, [
          10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0,
        ])
      Entropy => entropy_boundaries(column, labels)
      Stats =>
        match stats {
          Some(value) => {
            guard !value.bins[feature].is_empty() else {
              raise @lime.InvalidInput(
                "Stats discretizer requires bins for continuous features",
              )
            }
            unique_sorted(value.bins[feature])
          }
          None =>
            raise @lime.InvalidInput(
              "Stats discretizer requires training stats",
            )
        }
    }
    let boundaries = if raw_bins.is_empty() {
      let sorted = column.copy()
      sort_doubles(sorted)
      [percentile(sorted, 50.0)]
    } else {
      raw_bins
    }
    boundaries_all[feature] = boundaries
    let bin_count = boundaries.length() + 1
    let feature_name = names[feature]
    let bin_names : Array[String] = []
    bin_names.push("\{feature_name} <= \{format_2f(boundaries[0])}")
    for i in 0..<(boundaries.length() - 1) {
      bin_names.push(
        "\{format_2f(boundaries[i])} < \{feature_name} <= \{format_2f(boundaries[i + 1])}",
      )
    }
    bin_names.push(
      "\{feature_name} > \{format_2f(boundaries[boundaries.length() - 1])}",
    )
    names_all[feature] = bin_names
    match stats {
      Some(value) => {
        let feature_means = value.means[feature]
        let feature_stds = value.stds[feature]
        let feature_mins = value.mins[feature]
        let feature_maxs = value.maxs[feature]
        guard feature_means.length() == bin_count &&
          feature_stds.length() == bin_count &&
          feature_mins.length() == bin_count &&
          feature_maxs.length() == bin_count else {
          raise @lime.InvalidInput(
            "training stats per-bin arrays must match bin count",
          )
        }
        means_all[feature] = feature_means.copy()
        stds_all[feature] = feature_stds.copy()
        mins_all[feature] = feature_mins.copy()
        maxs_all[feature] = feature_maxs.copy()
      }
      None => {
        let column_min = column_min_max(column).0
        let column_max = column_min_max(column).1
        let sums = Array::make(bin_count, 0.0)
        let square_sums = Array::make(bin_count, 0.0)
        let counts = Array::make(bin_count, 0)
        let bin_indices = Array::make(rows, 0)
        for i in 0..<rows {
          let bin = count_boundaries_less(boundaries, column[i])
          bin_indices[i] = bin
          sums[bin] += column[i]
          square_sums[bin] += column[i] * column[i]
          counts[bin] += 1
        }
        let feature_means = Array::make(bin_count, 0.0)
        let feature_stds = Array::make(bin_count, 0.0)
        for bin in 0..<bin_count {
          if counts[bin] > 0 {
            let mean = sums[bin] / counts[bin].to_double()
            let variance = square_sums[bin] / counts[bin].to_double() -
              mean * mean
            feature_means[bin] = mean
            feature_stds[bin] = (if variance > 0.0 {
                variance.sqrt()
              } else {
                0.0
              }) +
              1.0e-11
          } else {
            feature_means[bin] = 0.0
            feature_stds[bin] = 1.0e-11
          }
        }
        let feature_mins : Array[Double] = [column_min]
        for boundary in boundaries {
          feature_mins.push(boundary)
        }
        let feature_maxs : Array[Double] = boundaries.copy()
        feature_maxs.push(column_max)
        means_all[feature] = feature_means
        stds_all[feature] = feature_stds
        mins_all[feature] = feature_mins
        maxs_all[feature] = feature_maxs
      }
    }
  }
  {
    width,
    continuous,
    boundaries: boundaries_all,
    names: names_all,
    means: means_all,
    stds: stds_all,
    mins: mins_all,
    maxs: maxs_all,
    rng: @random.Rng::new(seed),
  }
}

///|
fn column_min_max(column : Array[Double]) -> (Double, Double) {
  let mut minimum = column[0]
  let mut maximum = column[0]
  for i in 1..<column.length() {
    if column[i] < minimum {
      minimum = column[i]
    }
    if column[i] > maximum {
      maximum = column[i]
    }
  }
  (minimum, maximum)
}

///|
/// Return false for categorical columns and out-of-range indices.
pub fn Discretizer::is_continuous(self : Discretizer, feature : Int32) -> Bool {
  feature >= 0 && feature < self.width && self.continuous[feature]
}

///|
/// Return copies of the fitted cut points for each feature.
pub fn Discretizer::bin_boundaries(self : Discretizer) -> Array[Array[Double]] {
  self.boundaries.map(row => row.copy())
}

///|
/// Return copies of the human-readable interval names for each feature.
pub fn Discretizer::bin_names(self : Discretizer) -> Array[Array[String]] {
  self.names.map(row => row.copy())
}

///|
/// Export the fitted per-bin statistics in the same shape as `TrainingStats`.
pub fn Discretizer::stats(self : Discretizer) -> TrainingStats {
  let width = self.width
  let empty = Array::makei(width, _ => Array::make(0, 0.0))
  {
    means: self.means.map(row => row.copy()),
    stds: self.stds.map(row => row.copy()),
    mins: self.mins.map(row => row.copy()),
    maxs: self.maxs.map(row => row.copy()),
    feature_values: empty,
    feature_frequencies: empty,
    bins: self.boundaries.map(row => row.copy()),
  }
}

///|
/// Map continuous values to bin indices while preserving categorical values.
pub fn Discretizer::discretize_row(
  self : Discretizer,
  row : Array[Double],
) -> Array[Double] raise @lime.LimeError {
  guard row.length() == self.width else {
    raise @lime.InvalidInput("row width must match discretizer width")
  }
  let result = row.copy()
  for feature in 0..<self.width {
    guard row[feature].is_finite() else {
      raise @lime.InvalidInput("row values must be finite")
    }
    if self.continuous[feature] {
      let bin = count_boundaries_less(self.boundaries[feature], row[feature])
      result[feature] = bin.to_double()
    }
  }
  result
}

///|
/// Apply the fitted bins to each row in input order.
pub fn Discretizer::discretize(
  self : Discretizer,
  data : Array[Array[Double]],
) -> Array[Array[Double]] raise @lime.LimeError {
  let result : Array[Array[Double]] = []
  for row in data {
    result.push(self.discretize_row(row))
  }
  result
}

///|
/// Name of the discretized bin containing `raw_value`, or `None` for a
/// categorical feature.
pub fn Discretizer::feature_name_for_value(
  self : Discretizer,
  feature : Int32,
  raw_value : Double,
) -> String? {
  if !self.is_continuous(feature) {
    return None
  }
  let bin = count_boundaries_less(self.boundaries[feature], raw_value)
  Some(self.names[feature][bin])
}

///|
/// Map a row of discrete bin ids back to raw feature values, sampling from a
/// truncated normal within each bin. The supplied RNG is advanced.
pub fn Discretizer::undiscretize_row_with_rng(
  self : Discretizer,
  row : Array[Double],
  rng : @random.Rng,
) -> Array[Double] raise @lime.LimeError {
  guard row.length() == self.width else {
    raise @lime.InvalidInput("row width must match discretizer width")
  }
  let result = row.copy()
  for feature in 0..<self.width {
    if !self.continuous[feature] {
      continue
    }
    guard row[feature].is_finite() else {
      raise @lime.InvalidInput("bin index must be finite")
    }
    let rounded = @math.round(row[feature])
    guard abs_double(row[feature] - rounded) <= 1.0e-9 else {
      raise @lime.InvalidInput("bin index must be an integer")
    }
    let bin = rounded.to_int()
    guard bin >= 0 && bin < self.means[feature].length() else {
      raise @lime.InvalidInput("bin index out of range")
    }
    result[feature] = rng.truncated_normal(
      self.means[feature][bin],
      self.stds[feature][bin],
      self.mins[feature][bin],
      self.maxs[feature][bin],
    )
  }
  result
}

///|
/// Sample a value in each continuous bin, advancing the internal random stream.
pub fn Discretizer::undiscretize_row(
  self : Discretizer,
  row : Array[Double],
) -> Array[Double] raise @lime.LimeError {
  self.undiscretize_row_with_rng(row, self.rng)
}

///|
/// Restore rows using the supplied random stream in row order.
pub fn Discretizer::undiscretize_with_rng(
  self : Discretizer,
  data : Array[Array[Double]],
  rng : @random.Rng,
) -> Array[Array[Double]] raise @lime.LimeError {
  let result : Array[Array[Double]] = []
  for row in data {
    result.push(self.undiscretize_row_with_rng(row, rng))
  }
  result
}

///|
/// Restore rows using the internal stream. Recreate with the same seed to replay.
pub fn Discretizer::undiscretize(
  self : Discretizer,
  data : Array[Array[Double]],
) -> Array[Array[Double]] raise @lime.LimeError {
  self.undiscretize_with_rng(data, self.rng)
}
