///|
/// Result of SP-LIME submodular selection.
pub(all) struct SubmodularPickResult {
  explanations : Array[@lime.MultiExplanation]
  sp_explanations : Array[@lime.MultiExplanation]
  selected_indices : Array[Int32]
}

///|
fn sparse_abs(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
/// Greedy SP-LIME representative selection aligned with upstream
/// `SubmodularPick`: build the explanation matrix W over all feature labels,
/// importance `I_j = sqrt(sum_i |W_ij|)`, then greedily maximize weighted
/// feature coverage. `num_exps_desired` is clamped to the number of supplied
/// explanations; ties prefer the later remaining candidate, matching
/// upstream's `current >= best` loop.
pub fn submodular_pick(
  explanations : Array[@lime.MultiExplanation],
  num_exps_desired : Int32,
) -> SubmodularPickResult raise @lime.LimeError {
  guard !explanations.is_empty() else {
    raise @lime.LimeError::InvalidInput("no explanations provided")
  }
  guard num_exps_desired > 0 else {
    raise @lime.LimeError::InvalidInput("num_exps_desired must be positive")
  }
  let rows = explanations.length()
  let desired = if num_exps_desired < rows { num_exps_desired } else { rows }
  let feature_index : Map[String, Int32] = Map([])
  let mut feature_count = 0
  for explanation in explanations {
    for label in explanation.available_labels() {
      match explanation.explanation_for(label) {
        Some(entry) =>
          for feature in entry.features {
            if !feature_index.contains(feature.label) {
              feature_index[feature.label] = feature_count
              feature_count += 1
            }
          }
        None => ()
      }
    }
  }
  let weights = Array::makei(rows, _ => Array::make(feature_count, 0.0))
  for i in 0..<rows {
    let explanation = explanations[i]
    for label in explanation.available_labels() {
      match explanation.explanation_for(label) {
        Some(entry) =>
          for feature in entry.features {
            let column = feature_index[feature.label]
            weights[i][column] += feature.weight
          }
        None => ()
      }
    }
  }
  let importance = Array::make(feature_count, 0.0)
  for column in 0..<feature_count {
    let mut total = 0.0
    for i in 0..<rows {
      total += sparse_abs(weights[i][column])
    }
    importance[column] = total.sqrt()
  }
  let mut remaining = Array::makei(rows, i => i)
  let selected : Array[Int32] = []
  for _ in 0..<desired {
    let mut best_gain = -1.0
    let mut best_index : Int32 = -1
    let mut best_position = -1
    for position in 0..<remaining.length() {
      let candidate = remaining[position]
      let mut gain = 0.0
      for column in 0..<feature_count {
        let mut covered = sparse_abs(weights[candidate][column]) > 0.0
        if !covered {
          for previous in selected {
            if sparse_abs(weights[previous][column]) > 0.0 {
              covered = true
              break
            }
          }
        }
        if covered {
          gain += importance[column]
        }
      }
      if gain >= best_gain {
        best_gain = gain
        best_index = candidate
        best_position = position
      }
    }
    if best_position >= 0 {
      selected.push(best_index)
      let next : Array[Int32] = []
      for position in 0..<remaining.length() {
        if position != best_position {
          next.push(remaining[position])
        }
      }
      remaining = next
    }
  }
  let chosen : Array[@lime.MultiExplanation] = []
  for index in selected {
    chosen.push(explanations[index])
  }
  {
    explanations: explanations.copy(),
    sp_explanations: chosen,
    selected_indices: selected,
  }
}

///|
/// Candidate positions map back to original dataset rows via candidate_indices.
pub(all) struct DatasetPick {
  candidate_indices : Array[Int32]
  selected_rows : Array[Int32]
  selection : SubmodularPickResult
}

///|
/// Omit sample_size for full coverage. Sampling is without replacement.
/// Only selected candidates incur an explanation callback.
pub fn[T] pick_dataset(
  data : Array[T],
  explain : (T) -> @lime.MultiExplanation raise @lime.LimeError,
  num_exps_desired : Int32,
  sample_size? : Int32,
  seed~ : UInt64 = 42UL,
) -> DatasetPick raise @lime.LimeError {
  guard !data.is_empty() && num_exps_desired > 0 else {
    raise @lime.InvalidInput(
      "expected nonempty dataset and positive selection size",
    )
  }
  let candidate_indices = match sample_size {
    None => Array::makei(data.length(), i => i)
    Some(n) => {
      guard n > 0 else {
        raise @lime.InvalidInput("sample_size must be positive")
      }
      let perm = @random.Rng::new(seed).shuffle_indices(data.length())
      Array::makei(if n < perm.length() { n } else { perm.length() }, i => {
        perm[i]
      })
    }
  }
  let candidates = []
  for idx in candidate_indices {
    candidates.push(explain(data[idx]))
  }
  let selection = submodular_pick(candidates, num_exps_desired)
  let selected_rows = selection.selected_indices.map(i => candidate_indices[i])
  { candidate_indices, selected_rows, selection, }
}
