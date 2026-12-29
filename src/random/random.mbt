///|
/// Small deterministic PRNG and distribution helpers shared by the tabular and
/// discretizer implementations.
pub struct Rng {
  mut state : UInt64
}

///|
/// SplitMix64: deterministic across targets and independent of platform RNG.
pub fn Rng::new(seed : UInt64) -> Rng {
  { state: seed, }
}

///|
/// Advance the deterministic generator and return its next unsigned value.
pub fn Rng::next_u64(self : Rng) -> UInt64 {
  self.state += 0x9E3779B97F4A7C15UL
  let mut z = self.state
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL
  z ^ (z >> 31)
}

///|
/// Draw a uniform value in [0, 1) using 53 random bits.
pub fn Rng::next_double(self : Rng) -> Double {
  let bits = self.next_u64() >> 11
  bits.to_double() / 9007199254740992.0
}

///|
/// Standard normal draw via Box-Muller.
pub fn Rng::next_normal(self : Rng) -> Double {
  let mut u1 = self.next_double()
  while u1 <= 1.0e-15 {
    u1 = self.next_double()
  }
  let u2 = self.next_double()
  (-2.0 * @math.ln(u1)).sqrt() * @math.cos(2.0 * @math.PI * u2)
}

///|
/// Fisher-Yates permutation of `0..<length`.
pub fn Rng::shuffle_indices(self : Rng, length : Int32) -> Array[Int32] {
  let indices = Array::makei(length, i => i)
  for step in 0..<length {
    let i = length - 1 - step
    if i <= 0 {
      break
    }
    let pick = (self.next_double() * (i + 1).to_double()).to_int()
    let j = if pick >= 0 && pick <= i { pick } else { 0 }
    let tmp = indices[i]
    indices[i] = indices[j]
    indices[j] = tmp
  }
  indices
}

///|
/// Acklam's rational approximation to the standard normal quantile function.
pub fn normal_ppf(probability : Double) -> Double {
  let p = if probability < 1.0e-15 {
    1.0e-15
  } else if probability > 1.0 - 1.0e-15 {
    1.0 - 1.0e-15
  } else {
    probability
  }
  let a1 = -3.969683028665376e+01
  let a2 = 2.209460984245205e+02
  let a3 = -2.759285104469687e+02
  let a4 = 1.383577518672690e+02
  let a5 = -3.066479806614716e+01
  let a6 = 2.506628277459239e+00
  let b1 = -5.447609879822406e+01
  let b2 = 1.615858368580409e+02
  let b3 = -1.556989798598866e+02
  let b4 = 6.680131188771972e+01
  let b5 = -1.328068155288572e+01
  let c1 = -7.784894002430293e-03
  let c2 = -3.223964580411365e-01
  let c3 = -2.400758277161838e+00
  let c4 = -2.549732539343734e+00
  let c5 = 4.374664141464968e+00
  let c6 = 2.938163982698783e+00
  let d1 = 7.784695709041462e-03
  let d2 = 3.224671290700398e-01
  let d3 = 2.445134137142996e+00
  let d4 = 3.754408661907416e+00
  let p_low = 0.02425
  let p_high = 1.0 - p_low
  if p < p_low {
    let q = (-2.0 * @math.ln(p)).sqrt()
    (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
    ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0)
  } else if p <= p_high {
    let q = p - 0.5
    let r = q * q
    (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) *
    q /
    (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0)
  } else {
    let q = (-2.0 * @math.ln(1.0 - p)).sqrt()
    -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
    ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0)
  }
}

///|
/// Standard normal CDF using the Abramowitz-Stegun 7.1.26 erfc
/// approximation (absolute error below ~1.5e-7).
pub fn normal_cdf(x : Double) -> Double {
  if x == 0.0 {
    return 0.5
  }
  let z = (if x < 0.0 { -x } else { x }) / 2.0.sqrt()
  let t = 1.0 / (1.0 + 0.3275911 * z)
  let poly = (
      (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) *
      t +
      0.254829592
    ) *
    t
  let erfc = poly * @math.exp(-(z * z))
  if x >= 0.0 {
    1.0 - 0.5 * erfc
  } else {
    0.5 * erfc
  }
}

///|
/// Sample from N(mean, std^2) truncated to [low, high] via inverse CDF.
pub fn Rng::truncated_normal(
  self : Rng,
  mean : Double,
  std : Double,
  low : Double,
  high : Double,
) -> Double {
  if high <= low {
    return low
  }
  if !(std > 0.0) {
    let clamped = if mean < low {
      low
    } else if mean > high {
      high
    } else {
      mean
    }
    return clamped
  }
  let a = (low - mean) / std
  let b = (high - mean) / std
  let pa = normal_cdf(a)
  let pb = normal_cdf(b)
  if !(pb - pa > 1.0e-15) {
    let mid = (low + high) / 2.0
    return mid
  }
  let u = pa + self.next_double() * (pb - pa)
  let z = normal_ppf(u)
  let value = mean + z * std
  if value < low {
    low
  } else if value > high {
    high
  } else {
    value
  }
}

///|
/// Draw one value according to non-negative `probabilities` (normalized
/// internally). Empty or zero-sum input returns the first value or 0.0.
pub fn Rng::weighted_choice(
  self : Rng,
  values : Array[Double],
  probabilities : Array[Double],
) -> Double {
  if values.is_empty() {
    return 0.0
  }
  let mut total = 0.0
  for i in 0..<values.length() {
    if i < probabilities.length() && probabilities[i] > 0.0 {
      total += probabilities[i]
    }
  }
  if !(total > 0.0) {
    return values[0]
  }
  let target = self.next_double() * total
  let mut cumulative = 0.0
  for i in 0..<values.length() {
    let weight = if i < probabilities.length() {
      if probabilities[i] > 0.0 {
        probabilities[i]
      } else {
        0.0
      }
    } else {
      0.0
    }
    cumulative += weight
    if target <= cumulative {
      return values[i]
    }
  }
  values[values.length() - 1]
}

///|
/// Latin hypercube sample of the standard normal, shape `rows x cols`.
/// Each column uses one shuffled stratum per row and the inverse normal CDF.
pub fn Rng::lhs_standard_normal(
  self : Rng,
  rows : Int32,
  cols : Int32,
) -> Array[Array[Double]] {
  let result = Array::makei(rows, _ => Array::make(cols, 0.0))
  let denominator = rows.to_double()
  for j in 0..<cols {
    let order = self.shuffle_indices(rows)
    for i in 0..<rows {
      let u = (order[i].to_double() + self.next_double()) / denominator
      let clamped = if u < 1.0e-12 {
        1.0e-12
      } else if u > 1.0 - 1.0e-12 {
        1.0 - 1.0e-12
      } else {
        u
      }
      result[i][j] = normal_ppf(clamped)
    }
  }
  result
}
