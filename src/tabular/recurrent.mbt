///|
/// Time-series wrapper matching upstream `RecurrentTabularExplainer`: 3D
/// training data `(samples, timesteps, features)` is flattened feature-major
/// into 2D rows, and prediction callbacks receive reshaped 3D batches.
pub struct RecurrentTabularExplainer {
  inner : LimeTabularExplainer
  n_timesteps : Int32
  n_features : Int32
}

///|
fn flatten_recurrent_batch(
  data : Array[Array[Array[Double]]],
  n_timesteps : Int32,
  n_features : Int32,
) -> Array[Array[Double]] raise @lime.LimeError {
  guard !data.is_empty() else {
    raise @lime.InvalidInput("training data must not be empty")
  }
  let samples = data.length()
  guard n_timesteps > 0 && n_features > 0 else {
    raise @lime.InvalidInput("timesteps and features must be positive")
  }
  let flat_width = n_timesteps * n_features
  let result = Array::makei(samples, _ => Array::make(flat_width, 0.0))
  for s in 0..<samples {
    guard data[s].length() == n_timesteps else {
      raise @lime.InvalidInput("all samples must have equal timesteps")
    }
    for t in 0..<n_timesteps {
      guard data[s][t].length() == n_features else {
        raise @lime.InvalidInput("all timesteps must have equal features")
      }
      for f in 0..<n_features {
        let value = data[s][t][f]
        guard value.is_finite() else {
          raise @lime.InvalidInput("training data values must be finite")
        }
        result[s][f * n_timesteps + t] = value
      }
    }
  }
  result
}

///|
/// Fit background statistics from training samples ordered by time step, then feature.
pub fn RecurrentTabularExplainer::new(
  training_data : Array[Array[Array[Double]]],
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
  seed~ : UInt64 = 1UL,
) -> RecurrentTabularExplainer raise @lime.LimeError {
  guard !training_data.is_empty() else {
    raise @lime.InvalidInput("training data must not be empty")
  }
  let n_timesteps = training_data[0].length()
  guard n_timesteps > 0 else {
    raise @lime.InvalidInput("each sample must have at least one timestep")
  }
  guard training_data[0][0].length() > 0 else {
    raise @lime.InvalidInput("each timestep must have at least one feature")
  }
  let n_features = training_data[0][0].length()
  let flattened = flatten_recurrent_batch(
    training_data, n_timesteps, n_features,
  )
  let base_names = if feature_names.is_empty() {
    Array::makei(n_features, i => "feature_\{i}")
  } else {
    guard feature_names.length() == n_features else {
      raise @lime.InvalidInput(
        "feature_names length must match recurrent feature count",
      )
    }
    feature_names.copy()
  }
  let recurrent_names : Array[String] = []
  for f in 0..<n_features {
    for t in 0..<n_timesteps {
      recurrent_names.push("\{base_names[f]}_t-\{n_timesteps - (t + 1)}")
    }
  }
  let inner = LimeTabularExplainer::new(
    flattened,
    mode~,
    training_labels~,
    feature_names=recurrent_names,
    categorical_features~,
    categorical_names~,
    kernel_width~,
    kernel~,
    class_names~,
    feature_selection~,
    discretize_continuous~,
    discretizer~,
    sample_around_instance~,
    seed~,
  )
  { inner, n_timesteps, n_features, }
}

///|
/// Explain one time-by-feature matrix. Return a class score vector per sample in the prediction callback.
pub fn RecurrentTabularExplainer::explain_instance(
  self : RecurrentTabularExplainer,
  data_row : Array[Array[Double]],
  classifier_fn : (Array[Array[Array[Double]]]) -> Array[Array[Double]] raise @lime.LimeError,
  labels~ : Array[Int32] = [1],
  top_labels~ : Int32 = 0,
  num_features~ : Int32 = 10,
  num_samples~ : Int32 = 5000,
  distance_metric~ : DistanceMetric = Euclidean,
  sampling_method~ : SamplingMethod = Gaussian,
  model_regressor~ : @base.ModelRegressor? = None,
) -> @lime.MultiExplanation raise @lime.LimeError {
  let flattened = self.flatten_input(data_row)
  let wrapped = fn(
    rows : Array[Array[Double]],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    classifier_fn(self.reshape_batch(rows))
  }
  self.inner.explain_instance(
    flattened,
    wrapped,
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
/// Explain one sequence using a callback returning one finite score per sequence.
pub fn RecurrentTabularExplainer::explain_regression(
  self : RecurrentTabularExplainer,
  data_row : Array[Array[Double]],
  predict : (Array[Array[Array[Double]]]) -> Array[Double] raise @lime.LimeError,
  num_features~ : Int32 = 10,
  num_samples~ : Int32 = 5000,
  distance_metric~ : DistanceMetric = Euclidean,
  sampling_method~ : SamplingMethod = Gaussian,
  model_regressor~ : @base.ModelRegressor? = None,
) -> @lime.MultiExplanation raise @lime.LimeError {
  let flattened = self.flatten_input(data_row)
  let wrapped = fn(
    rows : Array[Array[Double]],
  ) -> Array[Double] raise @lime.LimeError {
    predict(self.reshape_batch(rows))
  }
  self.inner.explain_regression(
    flattened,
    wrapped,
    num_features~,
    num_samples~,
    distance_metric~,
    sampling_method~,
    model_regressor~,
  )
}

///|
fn RecurrentTabularExplainer::flatten_input(
  self : RecurrentTabularExplainer,
  data_row : Array[Array[Double]],
) -> Array[Double] raise @lime.LimeError {
  guard data_row.length() == self.n_timesteps else {
    raise @lime.InvalidInput("data_row timesteps mismatch")
  }
  let flattened = Array::make(self.n_timesteps * self.n_features, 0.0)
  for t in 0..<self.n_timesteps {
    guard data_row[t].length() == self.n_features else {
      raise @lime.InvalidInput("data_row feature mismatch")
    }
    for f in 0..<self.n_features {
      let value = data_row[t][f]
      guard value.is_finite() else {
        raise @lime.InvalidInput("data_row values must be finite")
      }
      flattened[f * self.n_timesteps + t] = value
    }
  }
  flattened
}

///|
fn RecurrentTabularExplainer::reshape_batch(
  self : RecurrentTabularExplainer,
  rows : Array[Array[Double]],
) -> Array[Array[Array[Double]]] {
  let n_timesteps = self.n_timesteps
  let n_features = self.n_features
  let batch : Array[Array[Array[Double]]] = []
  for row in rows {
    let sample = Array::makei(n_timesteps, _ => Array::make(n_features, 0.0))
    for f in 0..<n_features {
      for t in 0..<n_timesteps {
        sample[t][f] = row[f * n_timesteps + t]
      }
    }
    batch.push(sample)
  }
  batch
}
