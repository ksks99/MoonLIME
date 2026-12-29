///|
fn chars_of(text : String) -> Array[Char] {
  let chars : Array[Char] = []
  for ch in text {
    chars.push(ch)
  }
  chars
}

///|
fn chars_to_string(chars : Array[Char], start : Int32, end : Int32) -> String {
  let builder = StringBuilder()
  for i in start..<end {
    builder.write_char(chars[i])
  }
  builder.to_string()
}

///|
fn is_word_character(ch : Char) -> Bool {
  ch == '_' ||
  (match @ucd.general_category(ch).group() {
    L | N => true
    _ => false
  })
}

///|
fn tokenize_character_tokens(text : String) -> Array[String] {
  let tokens : Array[String] = []
  for ch in text {
    let builder = StringBuilder()
    builder.write_char(ch)
    tokens.push(builder.to_string())
  }
  tokens
}

///|
fn default_word_segments(raw : String) -> (Array[String], Array[Bool]) {
  let segments : Array[String] = []
  let flags : Array[Bool] = []
  let chars = chars_of(raw)
  let mut index = 0
  while index < chars.length() {
    let word = is_word_character(chars[index])
    let start = index
    while index < chars.length() && is_word_character(chars[index]) == word {
      index += 1
    }
    segments.push(chars_to_string(chars, start, index))
    flags.push(word)
  }
  (segments, flags)
}

///|
fn token_matches_at(
  chars : Array[Char],
  token_chars : Array[Char],
  position : Int32,
) -> Bool {
  if position + token_chars.length() > chars.length() {
    return false
  }
  for k in 0..<token_chars.length() {
    if chars[position + k] != token_chars[k] {
      return false
    }
  }
  true
}

///|
fn segment_with_callable_tokens(
  raw : String,
  tokens : Array[String],
) -> (Array[String], Array[Bool]) raise @lime.LimeError {
  let chars = chars_of(raw)
  let segments : Array[String] = []
  let flags : Array[Bool] = []
  let mut pointer = 0
  for token in tokens {
    if token.is_empty() {
      continue
    }
    let token_chars = chars_of(token)
    let mut match_position = -1
    let mut scan = pointer
    while scan <= chars.length() {
      if token_matches_at(chars, token_chars, scan) {
        match_position = scan
        break
      }
      scan += 1
    }
    guard match_position >= 0 else {
      raise @lime.LimeError::InvalidInput(
        "tokenization produced tokens that do not belong in string",
      )
    }
    if match_position > pointer {
      segments.push(chars_to_string(chars, pointer, match_position))
      flags.push(false)
    }
    segments.push(token)
    flags.push(true)
    pointer = match_position + token_chars.length()
  }
  if pointer < chars.length() {
    segments.push(chars_to_string(chars, pointer, chars.length()))
    flags.push(false)
  }
  (segments, flags)
}

///|
/// Keep separators verbatim so removing a token preserves the source layout.
fn split_segments(
  raw : String,
  pattern : String,
) -> (Array[String], Array[Bool]) raise @lime.LimeError {
  let re = @regexp.compile(pattern) catch {
    _ => raise @lime.InvalidInput("invalid split_expression")
  }
  let segments = []
  let flags = []
  let mut rest = raw[:]
  while !rest.is_empty() {
    let hit = re.execute(rest)
    if !hit.matched() {
      segments.push(rest.to_owned())
      flags.push(true)
      break
    }
    let prefix = hit.before()
    let suffix = hit.after()
    let end = rest.length() - suffix.length()
    guard end > prefix.length() else {
      raise @lime.InvalidInput("split_expression must consume a separator")
    }
    if !prefix.is_empty() {
      segments.push(prefix.to_owned())
      flags.push(true)
    }
    segments.push(rest[prefix.length():end].to_owned())
    flags.push(false)
    rest = suffix
  }
  (segments, flags)
}
