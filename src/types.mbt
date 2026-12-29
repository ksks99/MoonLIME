///|
pub(all) struct Config {
  samples : Int32
  max_features : Int32
  seed : UInt64
}

///|
/// Return the default sampling configuration (1000 samples, five features, seed 42).
pub fn defaults() -> Config {
  { samples: 1000, max_features: 5, seed: 42UL, }
}

///|
pub(all) struct FeatureWeight {
  index : Int32
  label : String
  weight : Double
}

///|
/// Weights refer to the interpretable representation, not raw inputs.
pub(all) struct Explanation {
  features : Array[FeatureWeight]
  intercept : Double
  model_score : Double
  local_score : Double
  weighted_r2 : Double
}

///|
#derive(Debug)
pub(all) suberror LimeError {
  InvalidInput(String)
  PredictionFailed(String)
  NotImplemented(String)
}

///|
/// Reject fewer than two samples or a nonpositive feature limit.
pub fn Config::validate(self : Config) -> Unit raise LimeError {
  guard self.samples >= 2 else { raise InvalidInput("samples must be >= 2") }
  guard self.max_features > 0 else {
    raise InvalidInput("max_features must be positive")
  }
}

///|
/// Output mode aligned with upstream LIME explanations.
pub(all) enum Mode {
  Classification
  Regression
}

///|
/// Feature selection strategy for the local surrogate, mirroring
/// `LimeBase.feature_selection` in upstream LIME.
pub(all) enum FeatureSelection {
  Auto
  ForwardSelection
  HighestWeights
  LassoPath
  /// Corresponds to upstream `'none'`: keep all features, ignoring the limit.
  AllFeatures
}

///|
/// Resolve `Auto` using the upstream rule: forward selection for at most six
/// requested features, otherwise highest weights.
pub fn FeatureSelection::resolve(
  self : FeatureSelection,
  num_features : Int32,
) -> FeatureSelection {
  match self {
    Auto => if num_features <= 6 { ForwardSelection } else { HighestWeights }
    other => other
  }
}
