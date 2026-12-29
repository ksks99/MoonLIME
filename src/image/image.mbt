///|
/// Row-major image data with 1 (grayscale) or 3 (RGB) channels.
pub(all) struct Image {
  width : Int32
  height : Int32
  channels : Int32
  data : Array[Double]
}

///|
/// Validate finite, interleaved row-major pixels. Channels must be 1 or 3.
pub fn Image::new(
  width : Int32,
  height : Int32,
  channels : Int32,
  data : Array[Double],
) -> Image raise @lime.LimeError {
  guard width > 0 && height > 0 else {
    raise @lime.LimeError::InvalidInput("image dimensions must be positive")
  }
  guard channels == 1 || channels == 3 else {
    raise @lime.LimeError::InvalidInput("image channels must be 1 or 3")
  }
  guard width <= data.length() / height / channels &&
    data.length() == width * height * channels else {
    raise @lime.LimeError::InvalidInput(
      "image data length must match width * height * channels",
    )
  }
  for value in data {
    guard value.is_finite() else {
      raise @lime.LimeError::InvalidInput("image values must be finite")
    }
  }
  { width, height, channels, data: data.copy(), }
}

///|
/// Copy the image and its pixel buffer so edits cannot affect the original.
pub fn Image::copy(self : Image) -> Image {
  {
    width: self.width,
    height: self.height,
    channels: self.channels,
    data: self.data.copy(),
  }
}

///|
/// Convert a grayscale image to RGB by duplicating the channel (upstream
/// `gray2rgb`); RGB images are copied.
pub fn Image::to_rgb(self : Image) -> Image {
  if self.channels == 3 {
    self.copy()
  } else {
    let pixel_count = self.width * self.height
    let data = Array::make(pixel_count * 3, 0.0)
    for i in 0..<pixel_count {
      let value = self.data[i]
      data[i * 3] = value
      data[i * 3 + 1] = value
      data[i * 3 + 2] = value
    }
    { width: self.width, height: self.height, channels: 3, data, }
  }
}

///|
fn Image::max_value(self : Image) -> Double {
  let mut maximum = self.data[0]
  for value in self.data {
    if value > maximum {
      maximum = value
    }
  }
  maximum
}

///|
/// Contiguous segment labels `0..<count` over an image grid.
pub(all) struct Segments {
  width : Int32
  height : Int32
  labels : Array[Int32]
  count : Int32
}

///|
/// Validate a row-major label per pixel. Region IDs must be contiguous from zero.
pub fn Segments::new(
  width : Int32,
  height : Int32,
  labels : Array[Int32],
) -> Segments raise @lime.LimeError {
  guard width > 0 && height > 0 else {
    raise @lime.LimeError::InvalidInput("segment dimensions must be positive")
  }
  guard width <= labels.length() / height && labels.length() == width * height else {
    raise @lime.LimeError::InvalidInput(
      "segment labels length must match width * height",
    )
  }
  let mut max_label = 0
  for label in labels {
    guard label >= 0 && label < labels.length() else {
      raise @lime.LimeError::InvalidInput(
        "segment labels must be in the pixel index range",
      )
    }
    if label > max_label {
      max_label = label
    }
  }
  let count = max_label + 1
  let seen = Array::make(count, false)
  for label in labels {
    seen[label] = true
  }
  for flag in seen {
    guard flag else {
      raise @lime.LimeError::InvalidInput(
        "segment labels must be contiguous from 0",
      )
    }
  }
  { width, height, labels: labels.copy(), count, }
}

///|
/// Return the number of distinct regions in this segmentation.
pub fn Segments::segment_count(self : Segments) -> Int32 {
  self.count
}

///|
/// Optional deterministic grid segmentation.
pub fn Segments::grid(
  width : Int32,
  height : Int32,
  rows : Int32,
  cols : Int32,
) -> Segments raise @lime.LimeError {
  guard rows > 0 && cols > 0 else {
    raise @lime.LimeError::InvalidInput("grid rows and cols must be positive")
  }
  guard rows <= height && cols <= width else {
    raise @lime.LimeError::InvalidInput("grid must not exceed image dimensions")
  }
  let labels = Array::make(width * height, 0)
  for y in 0..<height {
    for x in 0..<width {
      let row_block = y * rows / height
      let col_block = x * cols / width
      labels[y * width + x] = row_block * cols + col_block
    }
  }
  Segments::new(width, height, labels)
}

///|
/// Binary signed mask over the image grid: 1 positive, -1 negative, 0 unused.
pub(all) struct Mask {
  width : Int32
  height : Int32
  data : Array[Int32]
}

///|
pub(all) enum ImageDistanceMetric {
  Cosine
  Euclidean
  Manhattan
}

///|
pub(all) struct ImageExplanation {
  image : Image
  segments : Segments
  explanation : @lime.MultiExplanation
}

///|
fn image_abs(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
fn ImageExplanation::entry_for(
  self : ImageExplanation,
  label : Int32,
) -> @lime.LabelExplanation raise @lime.LimeError {
  for entry in self.explanation.explanations {
    if entry.label == label {
      return entry
    }
  }
  raise @lime.LimeError::InvalidInput("label not in explanation")
}

///|
/// List model labels for which local explanations were computed.
pub fn ImageExplanation::available_labels(
  self : ImageExplanation,
) -> Array[Int32] {
  self.explanation.available_labels()
}

///|
/// Return region names and signed weights for a selected class.
pub fn ImageExplanation::as_list(
  self : ImageExplanation,
  label~ : Int32 = 1,
) -> Array[(String, Double)] raise @lime.LimeError {
  let entry = self.entry_for(label)
  let result : Array[(String, Double)] = []
  for feature in entry.features {
    result.push((feature.label, feature.weight))
  }
  result
}

///|
/// Serialize the fitted explanation and class scores as JSON.
pub fn ImageExplanation::to_json(self : ImageExplanation) -> String {
  self.explanation.to_json()
}

///|
fn array_contains(values : Array[Int32], target : Int32) -> Bool {
  for value in values {
    if value == target {
      return true
    }
  }
  false
}

///|
/// Produce a highlighted image copy and signed superpixel mask matching
/// upstream `ImageExplanation.get_image_and_mask`.
pub fn ImageExplanation::get_image_and_mask(
  self : ImageExplanation,
  label : Int32,
  positive_only~ : Bool = true,
  negative_only~ : Bool = false,
  hide_rest~ : Bool = false,
  num_features~ : Int32 = 5,
  min_weight~ : Double = 0.0,
) -> (Image, Mask) raise @lime.LimeError {
  guard !(positive_only && negative_only) else {
    raise @lime.LimeError::InvalidInput(
      "positive_only and negative_only cannot both be true",
    )
  }
  guard num_features > 0 else {
    raise @lime.LimeError::InvalidInput("num_features must be positive")
  }
  let entry = self.entry_for(label)
  let width = self.image.width
  let height = self.image.height
  let channels = self.image.channels
  let pixel_count = width * height
  let temp_data = if hide_rest {
    Array::make(self.image.data.length(), 0.0)
  } else {
    self.image.data.copy()
  }
  let mask_data = Array::make(pixel_count, 0)
  let segments = self.segments.labels
  if positive_only || negative_only {
    let selected : Array[Int32] = []
    for feature in entry.features {
      if selected.length() >= num_features {
        break
      }
      let qualifies = if positive_only {
        feature.weight > 0.0 && feature.weight > min_weight
      } else {
        feature.weight < 0.0 && image_abs(feature.weight) > min_weight
      }
      if qualifies {
        selected.push(feature.index)
      }
    }
    for pixel in 0..<pixel_count {
      let segment_id = segments[pixel]
      if array_contains(selected, segment_id) {
        mask_data[pixel] = 1
        for channel in 0..<channels {
          let offset = pixel * channels + channel
          temp_data[offset] = self.image.data[offset]
        }
      }
    }
  } else {
    let maximum = self.image.max_value()
    let mut used = 0
    for feature in entry.features {
      if used >= num_features {
        break
      }
      used += 1
      if image_abs(feature.weight) < min_weight {
        continue
      }
      let segment_id = feature.index
      let negative = feature.weight < 0.0
      let mask_value = if negative { -1 } else { 1 }
      let channel_to_mark = if negative {
        0
      } else if channels > 1 {
        1
      } else {
        0
      }
      for pixel in 0..<pixel_count {
        if segments[pixel] == segment_id {
          mask_data[pixel] = mask_value
          for channel in 0..<channels {
            let offset = pixel * channels + channel
            temp_data[offset] = self.image.data[offset]
          }
          let mark_offset = pixel * channels + channel_to_mark
          temp_data[mark_offset] = maximum
        }
      }
    }
  }
  let result_image : Image = { width, height, channels, data: temp_data, }
  let result_mask : Mask = { width, height, data: mask_data, }
  (result_image, result_mask)
}

///|
fn validate_image_predictions(
  predictions : Array[Array[Double]],
  expected_rows : Int32,
) -> Int32 raise @lime.LimeError {
  guard predictions.length() == expected_rows else {
    raise @lime.LimeError::InvalidInput("expected one prediction row per image")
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
fn image_distance(
  left : Array[Double],
  right : Array[Double],
  metric : ImageDistanceMetric,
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
        sum += image_abs(left[j] - right[j])
      }
      sum
    }
  }
}

///|
fn choose_image_labels(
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
/// Full image explainer aligned with upstream `LimeImageExplainer`: superpixel
/// masking, batched prediction, per-label local explanations and signed masks.
pub struct LimeImageExplainer {
  kernel_width : Double
  kernel : @base.Kernel
  feature_selection : @lime.FeatureSelection
  seed : UInt64
}

///|
/// Configure region sampling, feature selection and the local kernel.
pub fn LimeImageExplainer::new(
  kernel_width~ : Double = 0.25,
  kernel~ : @base.Kernel? = None,
  feature_selection~ : @lime.FeatureSelection = @lime.FeatureSelection::Auto,
  seed~ : UInt64 = 1UL,
) -> LimeImageExplainer raise @lime.LimeError {
  guard kernel_width.is_finite() && kernel_width > 0.0 else {
    raise @lime.LimeError::InvalidInput(
      "kernel_width must be finite and positive",
    )
  }
  let effective_kernel = match kernel {
    Some(value) => value
    None => @base.Kernel::SqrtGaussian(kernel_width)
  }
  { kernel_width, kernel: effective_kernel, feature_selection, seed, }
}

///|
/// Predict batches of masked images and fit the requested classes. Supply hide_color to replace uniform regions.
pub fn LimeImageExplainer::explain_instance(
  self : LimeImageExplainer,
  image : Image,
  classifier_fn : (Array[Image]) -> Array[Array[Double]] raise @lime.LimeError,
  labels~ : Array[Int32] = [1],
  hide_color~ : Array[Double]? = None,
  top_labels~ : Int32 = 5,
  num_features~ : Int32 = 100000,
  num_samples~ : Int32 = 1000,
  batch_size~ : Int32 = 10,
  on_progress~ : ((Int32, Int32) -> Unit)? = None,
  random_seed~ : UInt64? = None,
  segmentation_fn~ : ((Image) -> Segments raise @lime.LimeError)? = None,
  distance_metric~ : ImageDistanceMetric = Cosine,
  model_regressor~ : @base.ModelRegressor? = None,
) -> ImageExplanation raise @lime.LimeError {
  guard num_features > 0 else {
    raise @lime.LimeError::InvalidInput("num_features must be positive")
  }
  guard num_samples >= 2 else {
    raise @lime.LimeError::InvalidInput("num_samples must be at least 2")
  }
  guard batch_size > 0 else {
    raise @lime.LimeError::InvalidInput("batch_size must be positive")
  }
  let rgb = image.to_rgb()
  let segments = match segmentation_fn {
    Some(segmenter) => segmenter(rgb)
    None => quickshift_segmentation(rgb, seed=random_seed.unwrap_or(self.seed))
  }
  guard segments.width == rgb.width && segments.height == rgb.height else {
    raise @lime.LimeError::InvalidInput(
      "segmentation dimensions must match image",
    )
  }
  validate_layout(segments)
  let pixel_count = rgb.width * rgb.height
  let channels = rgb.channels
  let fudged = rgb.copy()
  match hide_color {
    Some(color) => {
      guard color.length() == channels else {
        raise @lime.LimeError::InvalidInput(
          "hide_color length must match image channels",
        )
      }
      for value in color {
        guard value.is_finite() else {
          raise @lime.LimeError::InvalidInput(
            "hide_color values must be finite",
          )
        }
      }
      for pixel in 0..<pixel_count {
        for channel in 0..<channels {
          fudged.data[pixel * channels + channel] = color[channel]
        }
      }
    }
    None =>
      for segment in 0..<segments.segment_count() {
        let sums = Array::make(channels, 0.0)
        let mut count = 0
        for pixel in 0..<pixel_count {
          if segments.labels[pixel] == segment {
            count += 1
            for channel in 0..<channels {
              sums[channel] += rgb.data[pixel * channels + channel]
            }
          }
        }
        if count > 0 {
          for channel in 0..<channels {
            sums[channel] /= count.to_double()
          }
          for pixel in 0..<pixel_count {
            if segments.labels[pixel] == segment {
              for channel in 0..<channels {
                fudged.data[pixel * channels + channel] = sums[channel]
              }
            }
          }
        }
      }
  }
  let feature_count = segments.segment_count()
  let (data, prediction_rows) = self.data_labels(
    rgb,
    fudged,
    segments,
    classifier_fn,
    num_samples~,
    batch_size~,
    on_progress~,
  )
  let columns = validate_image_predictions(prediction_rows, num_samples)
  let chosen_labels = choose_image_labels(prediction_rows, labels, top_labels)
  let class_names = Array::makei(columns, i => i.to_string())
  let distances = Array::make(num_samples, 0.0)
  for i in 0..<num_samples {
    distances[i] = image_distance(data[i], data[0], distance_metric)
  }
  distances[0] = 0.0
  let feature_names = Array::makei(feature_count, i => "segment_\{i}")
  let explanation = @base.explain_labels(
    data,
    prediction_rows,
    distances,
    chosen_labels,
    num_features,
    mode=@lime.Mode::Classification,
    class_names~,
    feature_names~,
    kernel=self.kernel,
    feature_selection=self.feature_selection,
    alpha=1.0,
    model_regressor~,
  )
  let result : ImageExplanation = { image: rgb, segments, explanation, }
  result
}

///|
/// Pure MoonBit SVG rendering of the highlighted image and signed mask
/// produced by `get_image_and_mask`.
pub fn ImageExplanation::as_svg(
  self : ImageExplanation,
  label~ : Int32 = 1,
  cell_size~ : Int32 = 8,
  positive_only~ : Bool = false,
  negative_only~ : Bool = false,
  hide_rest~ : Bool = false,
  num_features~ : Int32 = 5,
  min_weight~ : Double = 0.0,
) -> String raise @lime.LimeError {
  guard cell_size > 0 else {
    raise @lime.LimeError::InvalidInput("cell_size must be positive")
  }
  let (highlighted, mask) = self.get_image_and_mask(
    label,
    positive_only~,
    negative_only~,
    hide_rest~,
    num_features~,
    min_weight~,
  )
  let width = highlighted.width
  let height = highlighted.height
  let channels = highlighted.channels
  let svg_width = width * cell_size
  let svg_height = height * cell_size
  let color_scale = if highlighted.max_value() <= 1.0 { 255.0 } else { 1.0 }
  let green_offset = if channels > 1 { 1 } else { 0 }
  let blue_offset = if channels > 2 { 2 } else { 0 }
  let builder = StringBuilder()
  builder.write_string(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"\{svg_width}\" height=\"\{svg_height}\" viewBox=\"0 0 \{svg_width} \{svg_height}\" role=\"img\">",
  )
  builder.write_string(
    "<title>MoonLIME image explanation label \{label}</title>",
  )
  builder.write_string(
    "<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>",
  )
  for y in 0..<height {
    for x in 0..<width {
      let pixel = y * width + x
      let offset = pixel * channels
      let r = @math.round(
        segment_clamp(highlighted.data[offset] * color_scale, 0.0, 255.0),
      ).to_int()
      let g = @math.round(
        segment_clamp(
          highlighted.data[offset + green_offset] * color_scale,
          0.0,
          255.0,
        ),
      ).to_int()
      let b = @math.round(
        segment_clamp(
          highlighted.data[offset + blue_offset] * color_scale,
          0.0,
          255.0,
        ),
      ).to_int()
      let stroke = if mask.data[pixel] < 0 {
        " stroke=\"#c62828\" stroke-width=\"1\""
      } else if mask.data[pixel] > 0 {
        " stroke=\"#2e7d32\" stroke-width=\"1\""
      } else {
        ""
      }
      builder.write_string(
        "<rect x=\"\{x * cell_size}\" y=\"\{y * cell_size}\" width=\"\{cell_size}\" height=\"\{cell_size}\" fill=\"rgb(\{r},\{g},\{b})\"\{stroke}/>",
      )
    }
  }
  builder.write_string("</svg>")
  builder.to_string()
}

///|
/// Produce binary masks and corresponding predictions independently of fitting.
/// The first row keeps all segments. Both images are converted to RGB.
pub fn LimeImageExplainer::data_labels(
  self : LimeImageExplainer,
  image : Image,
  replacement : Image,
  segments : Segments,
  classifier_fn : (Array[Image]) -> Array[Array[Double]] raise @lime.LimeError,
  num_samples~ : Int32 = 1000,
  batch_size~ : Int32 = 10,
  on_progress~ : ((Int32, Int32) -> Unit)? = None,
) -> (Array[Array[Double]], Array[Array[Double]]) raise @lime.LimeError {
  guard num_samples > 0 && batch_size > 0 else {
    raise @lime.InvalidInput("expected positive sample and batch sizes")
  }
  guard image.width == replacement.width &&
    image.height == replacement.height &&
    image.width == segments.width &&
    image.height == segments.height else {
    raise @lime.InvalidInput("mismatched image or segment dimensions")
  }
  validate_layout(segments)
  let rgb = image.to_rgb()
  let fudged = replacement.to_rgb()
  let channels = rgb.channels
  let pixel_count = rgb.width * rgb.height
  let feature_count = segments.segment_count()
  let rng = @random.Rng::new(self.seed)
  let data = Array::makei(num_samples, _ => Array::make(feature_count, 0.0))
  for i in 0..<num_samples {
    for feature in 0..<feature_count {
      data[i][feature] = if rng.next_double() < 0.5 { 1.0 } else { 0.0 }
    }
  }
  for feature in 0..<feature_count {
    data[0][feature] = 1.0
  }
  let prediction_rows : Array[Array[Double]] = []
  let mut expected_columns = -1
  let mut batch_images : Array[Image] = []
  let flush_batch = () => {
    if batch_images.is_empty() {
      return
    }
    let batch_predictions = classifier_fn(batch_images)
    let columns = validate_image_predictions(
      batch_predictions,
      batch_images.length(),
    )
    if expected_columns < 0 {
      expected_columns = columns
    } else {
      guard columns == expected_columns else {
        raise @lime.LimeError::InvalidInput(
          "prediction column count changed between batches",
        )
      }
    }
    for row in batch_predictions {
      prediction_rows.push(row.copy())
    }
    if on_progress is Some(report) {
      report(prediction_rows.length(), num_samples)
    }
    batch_images = []
  }
  for i in 0..<num_samples {
    let perturbed = rgb.copy()
    let row = data[i]
    for pixel in 0..<pixel_count {
      let segment = segments.labels[pixel]
      if row[segment] == 0.0 {
        for channel in 0..<channels {
          let offset = pixel * channels + channel
          perturbed.data[offset] = fudged.data[offset]
        }
      }
    }
    batch_images.push(perturbed)
    if batch_images.length() == batch_size {
      flush_batch()
    }
  }
  if !batch_images.is_empty() {
    flush_batch()
  }
  guard prediction_rows.length() == num_samples else {
    raise @lime.LimeError::InvalidInput(
      "expected one prediction row per perturbed image",
    )
  }
  (data, prediction_rows)
}

///|
/// A caller-provided segmenter can return a directly constructed value.
fn validate_layout(segments : Segments) -> Unit raise @lime.LimeError {
  let n = segments.labels.length()
  guard segments.width > 0 &&
    segments.height > 0 &&
    segments.width <= n / segments.height &&
    segments.width * segments.height == n &&
    segments.count > 0 &&
    segments.count <= n else {
    raise @lime.InvalidInput("inconsistent segment dimensions or count")
  }
  let seen = Array::make(segments.count, false)
  for label in segments.labels {
    guard label >= 0 && label < segments.count else {
      raise @lime.InvalidInput("segment index out of bounds")
    }
    seen[label] = true
  }
  for present in seen {
    guard present else { raise @lime.InvalidInput("missing segment index") }
  }
}
