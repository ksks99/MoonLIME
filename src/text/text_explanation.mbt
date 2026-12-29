///|
/// One highlighted occurrence of an explained text feature in the original
/// document. Offsets are UTF-16 code unit indices into the raw text.
pub(all) struct TextHighlight {
  feature_id : Int32
  text : String
  start : Int32
  end : Int32
  weight : Double
}

///|
/// Text explanation result bundling the shared multi-label explanation with
/// the indexed document (domain mapping, offsets and highlighting).
pub(all) struct TextExplanation {
  explanation : @lime.MultiExplanation
  indexed : IndexedString
}

///|
fn TextExplanation::entry_for(
  self : TextExplanation,
  label : Int32,
) -> @lime.LabelExplanation raise @lime.LimeError {
  match self.explanation.mode {
    @lime.Mode::Regression => {
      guard !self.explanation.explanations.is_empty() else {
        raise @lime.LimeError::InvalidInput("no explanation available")
      }
      self.explanation.explanations[0]
    }
    @lime.Mode::Classification => {
      for entry in self.explanation.explanations {
        if entry.label == label {
          return entry
        }
      }
      raise @lime.LimeError::InvalidInput("label not found in explanation")
    }
  }
}

///|
fn escape_text_html(text : String) -> String {
  let builder = StringBuilder()
  for ch in text {
    if ch == '&' {
      builder.write_string("&amp;")
    } else if ch == '<' {
      builder.write_string("&lt;")
    } else if ch == '>' {
      builder.write_string("&gt;")
    } else if ch == '"' {
      builder.write_string("&quot;")
    } else if ch == '\'' {
      builder.write_string("&#39;")
    } else {
      builder.write_char(ch)
    }
  }
  builder.to_string()
}

///|
/// List model labels for which local explanations were computed.
pub fn TextExplanation::available_labels(
  self : TextExplanation,
) -> Array[Int32] {
  self.explanation.available_labels()
}

///|
/// Return the original document before any features were masked.
pub fn TextExplanation::document_text(self : TextExplanation) -> String {
  self.indexed.raw_string()
}

///|
/// Mapped `(word, weight)` pairs. With `positions=True`, the label is
/// `word_start-end` style positions from `TextDomainMapper`.
pub fn TextExplanation::as_list(
  self : TextExplanation,
  label~ : Int32 = 1,
  positions~ : Bool = false,
  code_points~ : Bool = false,
) -> Array[(String, Double)] raise @lime.LimeError {
  let entry = self.entry_for(label)
  let result : Array[(String, Double)] = []
  for feature in entry.features {
    let name = if positions {
      if code_points {
        let name = self.indexed.word(feature.index)
        let starts = self.indexed
          .string_position(feature.index)
          .map(i => i.to_string())
        name + "_" + starts.join("-")
      } else {
        self.indexed.positions_label(feature.index)
      }
    } else {
      self.indexed.word(feature.index)
    }
    result.push((name, feature.weight))
  }
  result
}

///|
/// All occurrences of explained features with original text offsets and
/// weights, sorted by start offset.
pub fn TextExplanation::highlight_spans(
  self : TextExplanation,
  label~ : Int32 = 1,
) -> Array[TextHighlight] raise @lime.LimeError {
  let entry = self.entry_for(label)
  let spans : Array[TextHighlight] = []
  for feature in entry.features {
    guard feature.index >= 0 &&
      feature.index < self.indexed.occurrences.length() else {
      raise @lime.LimeError::InvalidInput("feature index out of range")
    }
    for segment_index in self.indexed.occurrences[feature.index] {
      let text = self.indexed.segments[segment_index]
      let start = self.indexed.segment_starts[segment_index]
      spans.push({
        feature_id: feature.index,
        text,
        start,
        end: start + text.length(),
        weight: feature.weight,
      })
    }
  }
  spans.sort_by((left, right) => {
    if left.start < right.start {
      -1
    } else if left.start > right.start {
      1
    } else if left.feature_id < right.feature_id {
      -1
    } else if left.feature_id > right.feature_id {
      1
    } else {
      0
    }
  })
  spans
}

///|
/// Self-contained HTML with weighted token highlighting (positive/negative
/// classes), replacing upstream's D3 notebook visualizer.
pub fn TextExplanation::highlight_html(
  self : TextExplanation,
  label~ : Int32 = 1,
) -> String raise @lime.LimeError {
  let builder = StringBuilder()
  builder.write_string("<!DOCTYPE html><html><head><meta charset=\"utf-8\">")
  builder.write_string("<title>MoonLIME text explanation</title>")
  builder.write_string(
    "<style>body{font-family:system-ui,sans-serif;margin:24px;color:#222}.lime-text{line-height:1.8;font-size:18px}mark.pos{background:#b7f0c2;color:#0f5c24}mark.neg{background:#ffc7c2;color:#8c1d18}</style>",
  )
  builder.write_string("</head><body><h1>MoonLIME text explanation</h1>")
  builder.write_string(
    "<p>Label \{label} (\{escape_text_html(self.indexed.raw_string())})</p>",
  )
  builder.write_string(self.highlight_fragment(label~))
  builder.write_string("</body></html>")
  builder.to_string()
}

///|
/// Render the escaped text as an embeddable div. Style mark.pos and mark.neg
/// in the host document. Raises InvalidInput for an unavailable label.
pub fn TextExplanation::highlight_fragment(
  self : TextExplanation,
  label~ : Int32 = 1,
) -> String raise @lime.LimeError {
  let entry = self.entry_for(label)
  let highlighted = Array::make(self.indexed.segments.length(), false)
  let weights = Array::make(self.indexed.segments.length(), 0.0)
  for feature in entry.features {
    guard feature.index >= 0 &&
      feature.index < self.indexed.occurrences.length() else {
      raise @lime.LimeError::InvalidInput("feature index out of range")
    }
    for segment_index in self.indexed.occurrences[feature.index] {
      highlighted[segment_index] = true
      weights[segment_index] = feature.weight
    }
  }
  let builder = StringBuilder()
  builder.write_string("<div class=\"lime-text\">")
  for segment_index in 0..<self.indexed.segments.length() {
    let text = self.indexed.segments[segment_index]
    if highlighted[segment_index] {
      let class_name = if weights[segment_index] >= 0.0 { "pos" } else { "neg" }
      builder.write_string(
        "<mark class=\"\{class_name}\" title=\"weight=\{weights[segment_index]}\">",
      )
      builder.write_string(escape_text_html(text))
      builder.write_string("</mark>")
    } else {
      builder.write_string(escape_text_html(text))
    }
  }
  builder.write_string("</div>")
  builder.to_string()
}

///|
/// Serialize the fitted explanation and class scores as JSON.
pub fn TextExplanation::to_json(self : TextExplanation) -> String {
  self.explanation.to_json()
}

///|
/// Pure MoonBit SVG feature-weight bar chart for the text explanation.
pub fn TextExplanation::as_svg(
  self : TextExplanation,
  label~ : Int32 = 1,
  width~ : Int32 = 640,
) -> String raise @lime.LimeError {
  self.explanation.as_svg(label~, width~)
}

///|
/// Write a self-contained highlighted document using a host-supplied writer.
pub fn TextExplanation::save_to_file(
  self : TextExplanation,
  path : String,
  write : (String, String) -> Unit raise,
  label~ : Int32 = 1,
) -> Unit raise {
  guard !path.is_empty() else { raise @lime.InvalidInput("empty output path") }
  write(path, self.highlight_html(label~))
}
