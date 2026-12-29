///|
fn svg_abs(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
fn render_feature_svg(
  features : Array[FeatureWeight],
  title : String,
  width : Int32,
) -> String {
  let effective_width = if width < 240 { 240 } else { width }
  let row_height = 26
  let header_height = 54
  let footer_height = 18
  let label_width = effective_width * 32 / 100
  let value_width = if effective_width >= 420 { 160 } else { 90 }
  let bar_area = effective_width - label_width - value_width
  let center_x = label_width + bar_area / 2
  let max_half = bar_area / 2 - 8
  let mut max_weight = 0.0
  for feature in features {
    let magnitude = svg_abs(feature.weight)
    if magnitude > max_weight {
      max_weight = magnitude
    }
  }
  if max_weight <= 0.0 {
    max_weight = 1.0
  }
  let row_count = features.length()
  let content_height = if row_count == 0 { 24 } else { row_count * row_height }
  let height = header_height + content_height + footer_height
  let builder = StringBuilder()
  builder.write_string(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"\{effective_width}\" height=\"\{height}\" viewBox=\"0 0 \{effective_width} \{height}\" role=\"img\">",
  )
  builder.write_string(
    "<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>",
  )
  builder.write_string("<title>\{html_escape(title)}</title>")
  builder.write_string(
    "<text x=\"12\" y=\"24\" font-family=\"system-ui,sans-serif\" font-size=\"15\" font-weight=\"600\" fill=\"#1f2328\">\{html_escape(title)}</text>",
  )
  builder.write_string(
    "<text x=\"12\" y=\"42\" font-family=\"system-ui,sans-serif\" font-size=\"11\" fill=\"#57606a\">green: positive contribution, red: negative contribution</text>",
  )
  builder.write_string(
    "<line x1=\"\{center_x}\" y1=\"\{header_height - 6}\" x2=\"\{center_x}\" y2=\"\{header_height + content_height}\" stroke=\"#d0d7de\" stroke-width=\"1\"/>",
  )
  if row_count == 0 {
    builder.write_string(
      "<text x=\"12\" y=\"\{header_height + 16}\" font-family=\"system-ui,sans-serif\" font-size=\"12\" fill=\"#57606a\">No features</text>",
    )
  } else {
    for i in 0..<row_count {
      let feature = features[i]
      let top = header_height + i * row_height
      let bar_y = top + 5
      let bar_height = row_height - 10
      let baseline = top + 17
      let bar_width = svg_abs(feature.weight) /
        max_weight *
        max_half.to_double()
      let positive = feature.weight >= 0.0
      let x = if positive {
        center_x.to_double()
      } else {
        center_x.to_double() - bar_width
      }
      let fill = if positive { "#2e7d32" } else { "#c62828" }
      let label_text = html_escape(feature.label)
      builder.write_string(
        "<text x=\"12\" y=\"\{baseline}\" font-family=\"system-ui,sans-serif\" font-size=\"12\" fill=\"#1f2328\">\{label_text}</text>",
      )
      builder.write_string(
        "<rect x=\"\{x}\" y=\"\{bar_y}\" width=\"\{bar_width}\" height=\"\{bar_height}\" rx=\"2\" fill=\"\{fill}\"/>",
      )
      builder.write_string(
        "<text x=\"\{effective_width - 10}\" y=\"\{baseline}\" text-anchor=\"end\" font-family=\"system-ui,sans-serif\" font-size=\"11\" fill=\"#1f2328\">\{feature.weight}</text>",
      )
    }
  }
  builder.write_string("</svg>")
  builder.to_string()
}

///|
/// Pure MoonBit SVG horizontal bar chart for one label explanation.
pub fn LabelExplanation::as_svg(
  self : LabelExplanation,
  width~ : Int32 = 640,
  title~ : String = "",
) -> String {
  let effective_title = if title.is_empty() {
    "Label \{self.label} | model_score=\{self.model_score} local_score=\{self.local_score} weighted_r2=\{self.weighted_r2}"
  } else {
    title
  }
  render_feature_svg(self.features, effective_title, width)
}

///|
/// Pure MoonBit SVG bar chart for the selected label (replaces upstream
/// matplotlib `as_pyplot_figure`).
pub fn MultiExplanation::as_svg(
  self : MultiExplanation,
  label~ : Int32 = 1,
  width~ : Int32 = 640,
) -> String raise LimeError {
  match self.mode {
    Regression => {
      guard !self.explanations.is_empty() else {
        raise InvalidInput("no explanation available")
      }
      let entry = self.explanations[0]
      let title = "Regression | \{class_title(self, entry.label)}"
      render_feature_svg(entry.features, title, width)
    }
    Classification => {
      for entry in self.explanations {
        if entry.label == label {
          let title = "Label \{entry.label}: \{class_title(self, entry.label)}"
          return render_feature_svg(entry.features, title, width)
        }
      }
      raise InvalidInput("label not found in explanation")
    }
  }
}

///|
/// Convert the simplified single-score `Explanation` into a general
/// `MultiExplanation` carrying one label entry.
pub fn Explanation::to_multi(
  self : Explanation,
  label~ : Int32 = 1,
  class_names~ : Array[String] = [],
) -> MultiExplanation {
  let entry : LabelExplanation = {
    label,
    features: self.features.copy(),
    intercept: self.intercept,
    local_score: self.local_score,
    model_score: self.model_score,
    weighted_r2: self.weighted_r2,
  }
  let result : MultiExplanation = {
    mode: Classification,
    class_names: class_names.copy(),
    predictions: [],
    explanations: [entry],
  }
  result
}

///|
/// `(label, weight)` pairs for the simplified explanation.
pub fn Explanation::as_list(self : Explanation) -> Array[(String, Double)] {
  let result : Array[(String, Double)] = []
  for feature in self.features {
    result.push((feature.label, feature.weight))
  }
  result
}

///|
/// Export the simplified explanation through the general JSON format.
pub fn Explanation::to_json(self : Explanation) -> String {
  self.to_multi().to_json()
}

///|
/// Pure MoonBit SVG bar chart for the simplified explanation.
pub fn Explanation::as_svg(self : Explanation, width~ : Int32 = 640) -> String {
  render_feature_svg(self.features, "MoonLIME explanation", width)
}

///|
/// Self-contained HTML table export for the simplified explanation.
pub fn Explanation::as_html(self : Explanation) -> String raise LimeError {
  self.to_multi().as_html()
}
