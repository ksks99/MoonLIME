///|
/// User-supplied local surrogate regressor protocol matching upstream
/// `model_regressor` (fit on the selected design, labels, and sample weights).
/// The callback returns a `@surrogate.Fit` with coefficients for the selected
/// columns, intercept, and weighted R².
pub(all) struct ModelRegressor {
  fitter : (Array[Array[Double]], Array[Double], Array[Double]) -> @surrogate.Fit raise @lime.LimeError
}

///|
/// Wrap a local fit callback taking the design matrix, scores and kernel weights.
pub fn ModelRegressor::new(
  fitter : (Array[Array[Double]], Array[Double], Array[Double]) -> @surrogate.Fit raise @lime.LimeError,
) -> ModelRegressor {
  { fitter, }
}

///|
/// Fit the supplied weighted rows. Return one coefficient per input column.
pub fn ModelRegressor::fit(
  self : ModelRegressor,
  design : Array[Array[Double]],
  scores : Array[Double],
  weights : Array[Double],
) -> @surrogate.Fit raise @lime.LimeError {
  (self.fitter)(design, scores, weights)
}
