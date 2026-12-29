///|
/// Word/token index preserving original segments, vocabulary occurrences and
/// UTF-16 offset positions. `bow = true` groups equal tokens; `bow = false`
/// gives each token occurrence its own feature id.
pub struct IndexedString {
  raw : String
  segments : Array[String]
  is_word : Array[Bool]
  segment_starts : Array[Int32]
  vocabulary : Array[String]
  occurrences : Array[Array[Int32]]
  bow : Bool
  mask_string : String
}

///|
fn IndexedString::from_parts(
  raw : String,
  segments : Array[String],
  flags : Array[Bool],
  bow : Bool,
  mask_string : String,
) -> IndexedString {
  let starts = Array::make(segments.length(), 0)
  let mut position = 0
  for i in 0..<segments.length() {
    starts[i] = position
    position += segments[i].length()
  }
  let vocabulary : Array[String] = []
  let occurrences : Array[Array[Int32]] = []
  let vocabulary_map : Map[String, Int32] = Map([])
  for i in 0..<segments.length() {
    if !flags[i] {
      continue
    }
    let token = segments[i]
    if bow {
      match vocabulary_map.get(token) {
        Some(id) => occurrences[id].push(i)
        None => {
          let id = vocabulary.length()
          vocabulary_map[token] = id
          vocabulary.push(token)
          occurrences.push([i])
        }
      }
    } else {
      vocabulary.push(token)
      occurrences.push([i])
    }
  }
  {
    raw,
    segments,
    is_word: flags,
    segment_starts: starts,
    vocabulary,
    occurrences,
    bow,
    mask_string,
  }
}

///|
/// Index the original text, preserving separators. With bow enabled, identical words share an ID.
pub fn IndexedString::new(
  raw : String,
  bow~ : Bool = true,
  mask_string~ : String = "UNKWORDZ",
  split_expression~ : String? = None,
  tokenizer~ : ((String) -> Array[String])? = None,
) -> IndexedString raise @lime.LimeError {
  let (segments, flags) = match (tokenizer, split_expression) {
    (Some(_), Some(_)) =>
      raise @lime.InvalidInput("choose tokenizer or split_expression")
    (Some(splitter), None) => segment_with_callable_tokens(raw, splitter(raw))
    (None, Some(pattern)) =>
      if pattern == "\\W+" {
        default_word_segments(raw)
      } else {
        split_segments(raw, pattern)
      }
    (None, None) => default_word_segments(raw)
  }
  IndexedString::from_parts(raw, segments, flags, bow, mask_string)
}

///|
/// Return the original text with all separators intact.
pub fn IndexedString::raw_string(self : IndexedString) -> String {
  self.raw
}

///|
/// Count distinct feature IDs, respecting the configured bag-of-words mode.
pub fn IndexedString::num_words(self : IndexedString) -> Int32 {
  self.vocabulary.length()
}

///|
/// Resolve a zero-based feature ID to its original text.
pub fn IndexedString::word(
  self : IndexedString,
  id : Int32,
) -> String raise @lime.LimeError {
  guard id >= 0 && id < self.vocabulary.length() else {
    raise @lime.LimeError::InvalidInput("word id out of range")
  }
  self.vocabulary[id]
}

///|
/// Start offsets (UTF-16 code units) of every occurrence of word `id`.
pub fn IndexedString::string_positions(
  self : IndexedString,
  id : Int32,
) -> Array[Int32] raise @lime.LimeError {
  guard id >= 0 && id < self.occurrences.length() else {
    raise @lime.LimeError::InvalidInput("word id out of range")
  }
  let result : Array[Int32] = []
  for segment_index in self.occurrences[id] {
    result.push(self.segment_starts[segment_index])
  }
  result
}

///|
/// `(text, start, end)` for every occurrence of word `id`.
pub fn IndexedString::word_spans(
  self : IndexedString,
  id : Int32,
) -> Array[(String, Int32, Int32)] raise @lime.LimeError {
  guard id >= 0 && id < self.occurrences.length() else {
    raise @lime.LimeError::InvalidInput("word id out of range")
  }
  let result : Array[(String, Int32, Int32)] = []
  for segment_index in self.occurrences[id] {
    let text = self.segments[segment_index]
    let start = self.segment_starts[segment_index]
    result.push((text, start, start + text.length()))
  }
  result
}

///|
/// Feature label used by upstream `TextDomainMapper.map_exp_ids` when
/// `positions=True`, e.g. `word_0-8`.
pub fn IndexedString::positions_label(
  self : IndexedString,
  id : Int32,
) -> String raise @lime.LimeError {
  let word = self.word(id)
  let positions = self.string_positions(id)
  let parts = positions.map(position => position.to_string())
  "\{word}_\{parts.join("-")}"
}

///|
/// Rebuild text after removing word ids. With `bow = true` all occurrences of
/// a word are removed; with `bow = false` removed token positions are replaced
/// by `mask_string`.
pub fn IndexedString::inverse_removing(
  self : IndexedString,
  words_to_remove : Array[Int32],
) -> String raise @lime.LimeError {
  let removed = Array::make(self.segments.length(), false)
  for id in words_to_remove {
    guard id >= 0 && id < self.occurrences.length() else {
      raise @lime.LimeError::InvalidInput("word id out of range")
    }
    for segment_index in self.occurrences[id] {
      removed[segment_index] = true
    }
  }
  let builder = StringBuilder()
  for segment_index in 0..<self.segments.length() {
    if self.is_word[segment_index] && removed[segment_index] {
      if !self.bow {
        builder.write_string(self.mask_string)
      }
    } else {
      builder.write_string(self.segments[segment_index])
    }
  }
  builder.to_string()
}

///|
/// Character-level index matching upstream `IndexedCharacters`.
pub struct IndexedCharacters {
  indexed : IndexedString
}

///|
/// Index Unicode code points. With bow enabled, repeated characters share a feature ID.
pub fn IndexedCharacters::new(
  raw : String,
  bow~ : Bool = true,
  mask_string~ : String? = None,
) -> IndexedCharacters raise @lime.LimeError {
  let mask = match mask_string {
    Some(value) => value
    None => "\u0000"
  }
  let indexed = IndexedString::new(
    raw,
    bow~,
    mask_string=mask,
    tokenizer=Some(tokenize_character_tokens),
  )
  { indexed, }
}

///|
/// Return the original text with all separators intact.
pub fn IndexedCharacters::raw_string(self : IndexedCharacters) -> String {
  self.indexed.raw_string()
}

///|
/// Count distinct feature IDs, respecting the configured bag-of-words mode.
pub fn IndexedCharacters::num_words(self : IndexedCharacters) -> Int32 {
  self.indexed.num_words()
}

///|
/// Resolve a zero-based feature ID to its original text.
pub fn IndexedCharacters::word(
  self : IndexedCharacters,
  id : Int32,
) -> String raise @lime.LimeError {
  self.indexed.word(id)
}

///|
/// Return all start offsets as UTF-16 code units.
pub fn IndexedCharacters::string_positions(
  self : IndexedCharacters,
  id : Int32,
) -> Array[Int32] raise @lime.LimeError {
  self.indexed.string_positions(id)
}

///|
/// Return each occurrence with its original text and UTF-16 span.
pub fn IndexedCharacters::word_spans(
  self : IndexedCharacters,
  id : Int32,
) -> Array[(String, Int32, Int32)] raise @lime.LimeError {
  self.indexed.word_spans(id)
}

///|
/// Build a display label that includes the original positions.
pub fn IndexedCharacters::positions_label(
  self : IndexedCharacters,
  id : Int32,
) -> String raise @lime.LimeError {
  self.indexed.positions_label(id)
}

///|
/// Reconstruct the text with the specified feature IDs removed or masked.
pub fn IndexedCharacters::inverse_removing(
  self : IndexedCharacters,
  words_to_remove : Array[Int32],
) -> String raise @lime.LimeError {
  self.indexed.inverse_removing(words_to_remove)
}

///|
/// Python-style positions counted in Unicode code points, including non-BMP characters.
pub fn IndexedString::string_position(
  self : IndexedString,
  id : Int32,
) -> Array[Int32] raise @lime.LimeError {
  let offsets = self.string_positions(id)
  let result = []
  let mut cursor = 0
  let mut point = 0
  for ch in self.raw {
    if result.length() == offsets.length() {
      break
    }
    if cursor == offsets[result.length()] {
      result.push(point)
    }
    cursor += if ch.to_int() > 65535 { 2 } else { 1 }
    point += 1
  }
  result
}

///|
/// Return start positions counted in Unicode code points.
pub fn IndexedCharacters::string_position(
  self : IndexedCharacters,
  id : Int32,
) -> Array[Int32] raise @lime.LimeError {
  self.indexed.string_position(id)
}
