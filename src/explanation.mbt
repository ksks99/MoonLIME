///|
/// One label's local explanation, aligned with the per-label entries stored by
/// upstream `Explanation` (`local_exp`, `intercept`, `local_pred`, `score`).
pub(all) struct LabelExplanation {
  label : Int32
  features : Array[FeatureWeight]
  intercept : Double
  local_score : Double
  model_score : Double
  weighted_r2 : Double
}

///|
/// A collection of label explanations plus the mode-specific header data
/// stored by upstream `Explanation` (`mode`, `class_names`, `predict_proba` or
/// `predicted_value` represented together as `predictions` for the instance).
pub(all) struct MultiExplanation {
  mode : Mode
  class_names : Array[String]
  predictions : Array[Double]
  explanations : Array[LabelExplanation]
}

///|
fn json_escape(text : String) -> String {
  let out = StringBuilder()
  for ch in text {
    if ch == '"' {
      out.write_string("\\\"")
    } else if ch == '\\' {
      out.write_string("\\\\")
    } else if ch == '\n' {
      out.write_string("\\n")
    } else if ch == '\r' {
      out.write_string("\\r")
    } else if ch == '\t' {
      out.write_string("\\t")
    } else if ch.to_int() < 32 {
      out.write_string("\\u00")
      let code = ch.to_int()
      let hex = "0123456789abcdef"
      match hex.get_char(code / 16 % 16) {
        Some(c) => out.write_char(c)
        None => out.write_char('0')
      }
      match hex.get_char(code % 16) {
        Some(c) => out.write_char(c)
        None => out.write_char('0')
      }
    } else {
      out.write_char(ch)
    }
  }
  out.to_string()
}

///|
fn html_escape(text : String) -> String {
  let out = StringBuilder()
  for ch in text {
    if ch == '&' {
      out.write_string("&amp;")
    } else if ch == '<' {
      out.write_string("&lt;")
    } else if ch == '>' {
      out.write_string("&gt;")
    } else if ch == '"' {
      out.write_string("&quot;")
    } else if ch == '\'' {
      out.write_string("&#39;")
    } else {
      out.write_char(ch)
    }
  }
  out.to_string()
}

///|
fn mode_name(mode : Mode) -> String {
  match mode {
    Classification => "classification"
    Regression => "regression"
  }
}

///|
/// Map feature ids/labels through a caller-supplied mapper. Ordering and
/// weights are preserved.
pub fn LabelExplanation::map_features(
  self : LabelExplanation,
  mapper : (Int32, String) -> (Int32, String),
) -> LabelExplanation {
  let mapped : Array[FeatureWeight] = []
  for feature in self.features {
    let (index, label) = mapper(feature.index, feature.label)
    mapped.push({ index, label, weight: feature.weight, })
  }
  let result : LabelExplanation = {
    label: self.label,
    features: mapped,
    intercept: self.intercept,
    local_score: self.local_score,
    model_score: self.model_score,
    weighted_r2: self.weighted_r2,
  }
  result
}

///|
/// Map feature ids/labels for every stored label explanation.
pub fn MultiExplanation::map_features(
  self : MultiExplanation,
  mapper : (Int32, String) -> (Int32, String),
) -> MultiExplanation {
  let mapped : Array[LabelExplanation] = []
  for entry in self.explanations {
    mapped.push(entry.map_features(mapper))
  }
  let result : MultiExplanation = {
    mode: self.mode,
    class_names: self.class_names.copy(),
    predictions: self.predictions.copy(),
    explanations: mapped,
  }
  result
}

///|
/// Feature list as `(label, weight)` pairs in explanation order.
pub fn LabelExplanation::as_list(
  self : LabelExplanation,
) -> Array[(String, Double)] {
  let result : Array[(String, Double)] = []
  for feature in self.features {
    result.push((feature.label, feature.weight))
  }
  result
}

///|
/// Labels for which an explanation is available, in stored order.
pub fn MultiExplanation::available_labels(
  self : MultiExplanation,
) -> Array[Int32] {
  self.explanations.map(entry => entry.label)
}

///|
/// Look up a result by model label, independent of the ranking order.
pub fn MultiExplanation::explanation_for(
  self : MultiExplanation,
  label : Int32,
) -> LabelExplanation? {
  for entry in self.explanations {
    if entry.label == label {
      return Some(entry)
    }
  }
  None
}

///|
/// Return `(label, weight)` pairs for `label`. Classification looks up the
/// requested label (default 1, matching upstream); regression ignores the
/// label and returns its single explanation.
pub fn MultiExplanation::as_list(
  self : MultiExplanation,
  label~ : Int32 = 1,
) -> Array[(String, Double)] raise LimeError {
  match self.mode {
    Classification => {
      for entry in self.explanations {
        if entry.label == label {
          return entry.as_list()
        }
      }
      raise InvalidInput("label not found in explanation")
    }
    Regression => {
      guard !self.explanations.is_empty() else {
        raise InvalidInput("no explanation available")
      }
      self.explanations[0].as_list()
    }
  }
}

///|
/// Map from label to `(feature_id, weight)` pairs, matching upstream
/// `Explanation.as_map`.
pub fn MultiExplanation::as_map(
  self : MultiExplanation,
) -> Map[Int32, Array[(Int32, Double)]] {
  let result : Map[Int32, Array[(Int32, Double)]] = Map([])
  for entry in self.explanations {
    let pairs : Array[(Int32, Double)] = []
    for feature in entry.features {
      pairs.push((feature.index, feature.weight))
    }
    result[entry.label] = pairs
  }
  result
}

///|
/// Serialize this label, its local fit and its ranked feature weights.
pub fn LabelExplanation::to_json(self : LabelExplanation) -> String {
  let feature_parts : Array[String] = []
  for feature in self.features {
    feature_parts.push(
      "{\"index\":\{feature.index},\"label\":\"\{json_escape(feature.label)}\",\"weight\":\{feature.weight}}",
    )
  }
  "{\"label\":\{self.label},\"features\":[\{feature_parts.join(",")}],\"intercept\":\{self.intercept},\"local_score\":\{self.local_score},\"model_score\":\{self.model_score},\"weighted_r2\":\{self.weighted_r2}}"
}

///|
/// Export the explanation as JSON. This is the portable result export; the
/// upstream HTML/D3 notebook bundle is replaced by `as_html` below.
pub fn MultiExplanation::to_json(self : MultiExplanation) -> String {
  let names : Array[String] = []
  for name in self.class_names {
    names.push("\"\{json_escape(name)}\"")
  }
  let prediction_parts : Array[String] = []
  for value in self.predictions {
    prediction_parts.push("\{value}")
  }
  let explanation_parts : Array[String] = []
  for entry in self.explanations {
    explanation_parts.push(entry.to_json())
  }
  "{\"mode\":\"\{mode_name(self.mode)}\",\"class_names\":[\{names.join(",")}],\"predictions\":[\{prediction_parts.join(",")}],\"explanations\":[\{explanation_parts.join(",")}]}"
}

///|
fn class_title(explanation : MultiExplanation, label : Int32) -> String {
  if label >= 0 && label < explanation.class_names.length() {
    explanation.class_names[label]
  } else {
    "label \{label}"
  }
}

///|
/// Self-contained HTML export with feature tables. No external JavaScript or
/// D3 bundle is required; this replaces upstream's notebook visualization.
pub fn MultiExplanation::as_html(
  self : MultiExplanation,
  labels~ : Array[Int32] = [],
  predict_proba~ : Bool = true,
  show_predicted_value~ : Bool = true,
) -> String raise LimeError {
  let selected : Array[LabelExplanation] = []
  if labels.is_empty() {
    for entry in self.explanations {
      selected.push(entry)
    }
  } else {
    for label in labels {
      let mut found = false
      for entry in self.explanations {
        if entry.label == label {
          selected.push(entry)
          found = true
        }
      }
      if !found {
        raise InvalidInput("label not found in explanation")
      }
    }
  }
  let parts : Array[String] = []
  parts.push("<!DOCTYPE html>")
  parts.push("<html><head><meta charset=\"utf-8\">")
  parts.push("<title>MoonLIME explanation</title>")
  parts.push(
    "<style>svg{max-width:100%;height:auto}summary{cursor:pointer;font-size:1.2em;font-weight:bold}body{font-family:system-ui,sans-serif;margin:24px;color:#222}table{border-collapse:collapse;margin:12px 0}th,td{border:1px solid #ccc;padding:4px 8px;text-align:left}th{background:#f4f4f4}.pos{color:#167d3a}.neg{color:#b3261e}</style>",
  )
  parts.push("</head><body>")
  parts.push("<h1>MoonLIME explanation</h1>")
  parts.push("<p>Mode: \{mode_name(self.mode)}</p>")
  let show_output = match self.mode {
    Classification => predict_proba
    Regression => show_predicted_value
  }
  if show_output && !self.predictions.is_empty() {
    parts.push("<h2>Model output</h2><ul>")
    for i in 0..<self.predictions.length() {
      let name = if i < self.class_names.length() {
        self.class_names[i]
      } else {
        "output_\{i}"
      }
      parts.push("<li>\{html_escape(name)}: \{self.predictions[i]}</li>")
    }
    parts.push("</ul>")
  }
  for entry in selected {
    parts.push("<section><details open><summary>")
    parts.push(
      "<span>Label \{entry.label}: \{html_escape(class_title(self, entry.label))}</span></summary>",
    )
    parts.push(
      "<p>model_score: \{entry.model_score}; local_score: \{entry.local_score}; weighted_r2: \{entry.weighted_r2}</p>",
    )
    parts.push(entry.as_svg())
    parts.push(
      "<table><thead><tr><th>feature</th><th>index</th><th>weight</th></tr></thead><tbody>",
    )
    for feature in entry.features {
      let cls = if feature.weight >= 0.0 { "pos" } else { "neg" }
      parts.push(
        "<tr><td>\{html_escape(feature.label)}</td><td>\{feature.index}</td><td class=\"\{cls}\">\{feature.weight}</td></tr>",
      )
    }
    parts.push("</tbody></table>")
    parts.push("</details></section>")
  }
  parts.push("</body></html>")
  parts.join("\n")
}

///|
/// Export a standalone document through the host's text writer.
/// An invalid label never opens the destination. Writer errors propagate.
pub fn MultiExplanation::save_to_file(
  self : MultiExplanation,
  path : String,
  write : (String, String) -> Unit raise,
  labels~ : Array[Int32] = [],
  predict_proba~ : Bool = true,
  show_predicted_value~ : Bool = true,
) -> Unit raise {
  guard !path.is_empty() else {
    raise LimeError::InvalidInput("empty output path")
  }
  write(path, self.as_html(labels~, predict_proba~, show_predicted_value~))
}

///|
/// Render HTML and pass the path and document to the writer. Writer errors propagate.
pub fn Explanation::save_to_file(
  self : Explanation,
  path : String,
  write : (String, String) -> Unit raise,
) -> Unit raise {
  self.to_multi().save_to_file(path, write)
}
