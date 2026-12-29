///|
/// Pure MoonBit image segmentation algorithms: Quickshift-style mode seeking,
/// SLIC superpixels, and Felzenszwalb graph segmentation.
pub(all) enum SegmentationAlgorithm {
  Quickshift(
    kernel_size~ : Int32,
    max_dist~ : Double,
    ratio~ : Double,
    seed~ : UInt64,
  )
  Slic(
    n_segments~ : Int32,
    compactness~ : Double,
    max_iter~ : Int32,
    sigma~ : Double,
  )
  Felzenszwalb(scale~ : Double, sigma~ : Double, min_size~ : Int32)
}

///|
/// Partition the image with the parameters stored in this algorithm variant.
pub fn SegmentationAlgorithm::apply(
  self : SegmentationAlgorithm,
  image : Image,
) -> Segments raise @lime.LimeError {
  match self {
    Quickshift(kernel_size~, max_dist~, ratio~, seed~) =>
      quickshift_segmentation(
        image,
        kernel_size~,
        max_dist~,
        ratio~,
        sigma=0.0,
        convert_to_lab=true,
        seed~,
      )
    Slic(n_segments~, compactness~, max_iter~, sigma~) =>
      slic_segmentation(
        image,
        n_segments~,
        compactness~,
        max_iter~,
        sigma~,
        enforce_connectivity=true,
      )
    Felzenszwalb(scale~, sigma~, min_size~) =>
      felzenszwalb_segmentation(image, scale~, sigma~, min_size~)
  }
}

///|
fn segment_clamp(value : Double, lower : Double, upper : Double) -> Double {
  if value < lower {
    lower
  } else if value > upper {
    upper
  } else {
    value
  }
}

///|
fn gaussian_kernel_for_sigma(sigma : Double) -> (Int32, Array[Double]) {
  let raw_radius = @math.ceil(3.0 * sigma).to_int()
  let radius = if raw_radius < 1 { 1 } else { raw_radius }
  let kernel = Array::make(2 * radius + 1, 0.0)
  let mut total = 0.0
  for offset in 0..<(2 * radius + 1) {
    let x = (offset - radius).to_double()
    let value = @math.exp(-(x * x) / (2.0 * sigma * sigma))
    kernel[offset] = value
    total += value
  }
  for i in 0..<kernel.length() {
    kernel[i] /= total
  }
  (radius, kernel)
}

///|
fn gaussian_blur_rgb(image : Image, sigma : Double) -> Image {
  if !(sigma > 0.0) {
    return image.copy()
  }
  let (radius, kernel) = gaussian_kernel_for_sigma(sigma)
  let width = image.width
  let height = image.height
  let channels = image.channels
  let temp = Array::make(image.data.length(), 0.0)
  let result = Array::make(image.data.length(), 0.0)
  for y in 0..<height {
    for x in 0..<width {
      for channel in 0..<channels {
        let mut sum = 0.0
        for offset in 0..<kernel.length() {
          let sx = segment_clamp(
            (x + offset - radius).to_double(),
            0.0,
            (width - 1).to_double(),
          ).to_int()
          let pixel_index = (y * width + sx) * channels + channel
          sum += image.data[pixel_index] * kernel[offset]
        }
        temp[(y * width + x) * channels + channel] = sum
      }
    }
  }
  for y in 0..<height {
    for x in 0..<width {
      for channel in 0..<channels {
        let mut sum = 0.0
        for offset in 0..<kernel.length() {
          let sy = segment_clamp(
            (y + offset - radius).to_double(),
            0.0,
            (height - 1).to_double(),
          ).to_int()
          let pixel_index = (sy * width + x) * channels + channel
          sum += temp[pixel_index] * kernel[offset]
        }
        result[(y * width + x) * channels + channel] = sum
      }
    }
  }
  { width, height, channels, data: result, }
}

///|
fn image_color_scale(image : Image) -> Double {
  let maximum = image.max_value()
  if maximum <= 1.0 {
    1.0
  } else if maximum <= 255.0 {
    1.0 / 255.0
  } else {
    1.0 / maximum
  }
}

///|
fn rgb_to_lab_values(
  r : Double,
  g : Double,
  b : Double,
) -> (Double, Double, Double) {
  let linear = fn(channel : Double) -> Double {
    if channel <= 0.04045 {
      channel / 12.92
    } else {
      @math.pow((channel + 0.055) / 1.055, 2.4)
    }
  }
  let lr = linear(segment_clamp(r, 0.0, 1.0))
  let lg = linear(segment_clamp(g, 0.0, 1.0))
  let lb = linear(segment_clamp(b, 0.0, 1.0))
  let x = (0.4124564 * lr + 0.3575761 * lg + 0.1804375 * lb) / 0.95047
  let y = 0.2126729 * lr + 0.7151522 * lg + 0.0721750 * lb
  let z = (0.0193339 * lr + 0.1191920 * lg + 0.9503041 * lb) / 1.08883
  let f = fn(value : Double) -> Double {
    if value > 0.008856 {
      @math.cbrt(value)
    } else {
      7.787 * value + 16.0 / 116.0
    }
  }
  let fx = f(x)
  let fy = f(y)
  let fz = f(z)
  (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

///|
fn image_lab_pixels(
  image : Image,
  convert_to_lab : Bool,
) -> (Array[Double], Array[Double], Array[Double]) {
  let rgb = image.to_rgb()
  let width = rgb.width
  let height = rgb.height
  let pixel_count = width * height
  let scale = image_color_scale(rgb)
  let first = Array::make(pixel_count, 0.0)
  let second = Array::make(pixel_count, 0.0)
  let third = Array::make(pixel_count, 0.0)
  for pixel in 0..<pixel_count {
    let r = segment_clamp(rgb.data[pixel * 3] * scale, 0.0, 1.0)
    let g = segment_clamp(rgb.data[pixel * 3 + 1] * scale, 0.0, 1.0)
    let b = segment_clamp(rgb.data[pixel * 3 + 2] * scale, 0.0, 1.0)
    if convert_to_lab {
      let (l_value, a_value, b_value) = rgb_to_lab_values(r, g, b)
      first[pixel] = l_value
      second[pixel] = a_value
      third[pixel] = b_value
    } else {
      first[pixel] = r
      second[pixel] = g
      third[pixel] = b
    }
  }
  (first, second, third)
}

///|
fn relabel_connected_components(
  labels : Array[Int32],
  width : Int32,
  height : Int32,
  enforce_connectivity : Bool,
  min_area~ : Int32 = 1,
) -> Segments raise @lime.LimeError {
  let pixel_count = width * height
  if !enforce_connectivity {
    let remap = Array::make(pixel_count + 1, -1)
    let relabeled = Array::make(pixel_count, 0)
    let mut next_label = 0
    for i in 0..<pixel_count {
      let original = labels[i]
      if original < 0 {
        raise @lime.LimeError::InvalidInput(
          "segmentation produced negative label",
        )
      }
      let mut mapped = if original <= pixel_count {
        remap[original]
      } else {
        -1
      }
      if mapped < 0 {
        mapped = next_label
        if original <= pixel_count {
          remap[original] = mapped
        }
        next_label += 1
      }
      relabeled[i] = mapped
    }
    return Segments::new(width, height, relabeled)
  }
  let queue = Array::make(pixel_count, 0)
  let visited = Array::make(pixel_count, false)
  let result = Array::make(pixel_count, 0)
  let mut next_label = 0
  for start in 0..<pixel_count {
    if visited[start] {
      continue
    }
    let original = labels[start]
    let mut adjacent = -1
    let mut head = 0
    let mut tail = 1
    queue[0] = start
    visited[start] = true
    while head < tail {
      let current = queue[head]
      head += 1
      result[current] = next_label
      let x = current % width
      let y = current / width
      let neighbors : Array[Int32?] = [
        if x > 0 {
          Some(current - 1)
        } else {
          None
        },
        if x + 1 < width {
          Some(current + 1)
        } else {
          None
        },
        if y > 0 {
          Some(current - width)
        } else {
          None
        },
        if y + 1 < height {
          Some(current + width)
        } else {
          None
        },
      ]
      for neighbor in neighbors {
        match neighbor {
          Some(next) =>
            if !visited[next] && labels[next] == original {
              visited[next] = true
              queue[tail] = next
              tail += 1
            } else if visited[next] &&
              result[next] != next_label &&
              labels[next] != original {
              adjacent = result[next]
            }
          None => ()
        }
      }
    }
    if tail < min_area {
      let adjacent = if adjacent < 0 { next_label } else { adjacent }
      for i in 0..<tail {
        result[queue[i]] = adjacent
      }
    } else {
      next_label += 1
    }
  }
  Segments::new(width, height, result)
}

///|
/// Felzenszwalb-Huttenlocher graph-based segmentation using 8-neighbor color
/// edge weights, union-find merging, and a min-size post pass.
pub fn felzenszwalb_segmentation(
  image : Image,
  scale~ : Double = 1.0,
  sigma~ : Double = 0.8,
  min_size~ : Int32 = 20,
) -> Segments raise @lime.LimeError {
  guard scale.is_finite() && scale >= 0.0 else {
    raise @lime.LimeError::InvalidInput("scale must be finite and non-negative")
  }
  guard sigma.is_finite() && sigma >= 0.0 else {
    raise @lime.LimeError::InvalidInput("sigma must be finite and non-negative")
  }
  guard min_size > 0 else {
    raise @lime.LimeError::InvalidInput("min_size must be positive")
  }
  let rgb = image.to_rgb()
  let work = if sigma > 0.0 {
    gaussian_blur_rgb(rgb, sigma)
  } else {
    rgb.copy()
  }
  let width = work.width
  let height = work.height
  let pixel_count = width * height
  let scale_factor = image_color_scale(work)
  let pixels = Array::makei(pixel_count, i => {
    let r = work.data[i * 3] * scale_factor
    let g = work.data[i * 3 + 1] * scale_factor
    let b = work.data[i * 3 + 2] * scale_factor
    (r, g, b)
  })
  let edges : Array[(Double, Int32, Int32)] = []
  let add_edge = (x1 : Int32, y1 : Int32, x2 : Int32, y2 : Int32) => {
    let left = y1 * width + x1
    let right = y2 * width + x2
    let (lr, lg, lb) = pixels[left]
    let (rr, rg, rb) = pixels[right]
    let dr = lr - rr
    let dg = lg - rg
    let db = lb - rb
    let weight = (dr * dr + dg * dg + db * db).sqrt()
    edges.push((weight, left, right))
  }
  for y in 0..<height {
    for x in 0..<width {
      if x + 1 < width {
        add_edge(x, y, x + 1, y)
      }
      if y + 1 < height {
        add_edge(x, y, x, y + 1)
      }
      if x + 1 < width && y + 1 < height {
        add_edge(x, y, x + 1, y + 1)
      }
      if x > 0 && y + 1 < height {
        add_edge(x, y, x - 1, y + 1)
      }
    }
  }
  edges.sort_by((left, right) => {
    if left.0 < right.0 {
      -1
    } else if left.0 > right.0 {
      1
    } else if left.1 < right.1 {
      -1
    } else if left.1 > right.1 {
      1
    } else if left.2 < right.2 {
      -1
    } else if left.2 > right.2 {
      1
    } else {
      0
    }
  })
  let parent = Array::makei(pixel_count, i => i)
  let sizes = Array::make(pixel_count, 1)
  let internal_difference = Array::make(pixel_count, 0.0)
  let find = fn(root_start : Int32) -> Int32 {
    let mut root = root_start
    while parent[root] != root {
      parent[root] = parent[parent[root]]
      root = parent[root]
    }
    root
  }
  for edge in edges {
    let (weight, left, right) = edge
    let root_left = find(left)
    let root_right = find(right)
    if root_left != root_right {
      let threshold_left = internal_difference[root_left] +
        scale / 255.0 / sizes[root_left].to_double()
      let threshold_right = internal_difference[root_right] +
        scale / 255.0 / sizes[root_right].to_double()
      if weight < threshold_left && weight < threshold_right {
        if sizes[root_left] < sizes[root_right] {
          parent[root_left] = root_right
          sizes[root_right] += sizes[root_left]
          internal_difference[root_right] = weight
        } else {
          parent[root_right] = root_left
          sizes[root_left] += sizes[root_right]
          internal_difference[root_left] = weight
        }
      }
    }
  }
  for edge in edges {
    let (_, left, right) = edge
    let root_left = find(left)
    let root_right = find(right)
    if root_left != root_right &&
      (sizes[root_left] < min_size || sizes[root_right] < min_size) {
      if sizes[root_left] < sizes[root_right] {
        parent[root_left] = root_right
        sizes[root_right] += sizes[root_left]
      } else {
        parent[root_right] = root_left
        sizes[root_left] += sizes[root_right]
      }
    }
  }
  let labels = Array::make(pixel_count, 0)
  for pixel in 0..<pixel_count {
    labels[pixel] = find(pixel)
  }
  relabel_connected_components(labels, width, height, false)
}

///|
fn min_int(left : Int32, right : Int32) -> Int32 {
  if left < right {
    left
  } else {
    right
  }
}

///|
/// SLIC superpixel segmentation in CIELAB color space with spatial regularity
/// controlled by `compactness`.
pub fn slic_segmentation(
  image : Image,
  n_segments~ : Int32 = 100,
  compactness~ : Double = 10.0,
  max_iter~ : Int32 = 10,
  sigma~ : Double = 0.0,
  enforce_connectivity~ : Bool = true,
) -> Segments raise @lime.LimeError {
  guard n_segments > 0 else {
    raise @lime.LimeError::InvalidInput("n_segments must be positive")
  }
  guard compactness.is_finite() && compactness > 0.0 else {
    raise @lime.LimeError::InvalidInput(
      "compactness must be finite and positive",
    )
  }
  guard max_iter > 0 else {
    raise @lime.LimeError::InvalidInput("max_iter must be positive")
  }
  guard sigma.is_finite() && sigma >= 0.0 else {
    raise @lime.LimeError::InvalidInput("sigma must be finite and non-negative")
  }
  let rgb = image.to_rgb()
  let prepared = if sigma > 0.0 {
    gaussian_blur_rgb(rgb, sigma)
  } else {
    rgb.copy()
  }
  let width = prepared.width
  let height = prepared.height
  let pixel_count = width * height
  let (lab_l, lab_a, lab_b) = image_lab_pixels(prepared, true)
  let target = if n_segments > pixel_count { pixel_count } else { n_segments }
  let raw_step = (pixel_count.to_double() / target.to_double()).sqrt().to_int()
  let step = if raw_step < 1 { 1 } else { raw_step }
  let grid_w = (width + step - 1) / step
  let grid_h = (height + step - 1) / step
  let cluster_count = grid_w * grid_h
  let center_x = Array::make(cluster_count, 0.0)
  let center_y = Array::make(cluster_count, 0.0)
  let center_l = Array::make(cluster_count, 0.0)
  let center_a = Array::make(cluster_count, 0.0)
  let center_b = Array::make(cluster_count, 0.0)
  let mut cluster_index = 0
  for row in 0..<grid_h {
    for column in 0..<grid_w {
      let x_start = column * step
      let x_end = min_int(width, x_start + step)
      let y_start = row * step
      let y_end = min_int(height, y_start + step)
      // Seed at integer grid positions. First assignment uses spatial distances.
      center_x[cluster_index] = ((x_start + x_end) / 2).to_double()
      center_y[cluster_index] = ((y_start + y_end) / 2).to_double()
      cluster_index += 1
    }
  }
  let compactness_term = compactness / step.to_double()
  let distances = Array::make(pixel_count, 0.0)
  let labels = Array::make(pixel_count, -1)
  for iteration in 0..<max_iter {
    for i in 0..<pixel_count {
      distances[i] = 1.0e300
      labels[i] = -1
    }
    for cluster in 0..<cluster_count {
      let cx = center_x[cluster]
      let cy = center_y[cluster]
      let radius = 2 * step
      let y_start = if cy.to_int() < radius { 0 } else { cy.to_int() - radius }
      let y_end = min_int(height - 1, cy.to_int() + radius)
      let x_start = if cx.to_int() < radius { 0 } else { cx.to_int() - radius }
      let x_end = min_int(width - 1, cx.to_int() + radius)
      let y_limit = y_end + 1
      let x_limit = x_end + 1
      for y in y_start..<y_limit {
        for x in x_start..<x_limit {
          let pixel = y * width + x
          let dl = lab_l[pixel] - center_l[cluster]
          let da = lab_a[pixel] - center_a[cluster]
          let db = lab_b[pixel] - center_b[cluster]
          let color_distance = if iteration == 0 {
            0.0
          } else {
            dl * dl + da * da + db * db
          }
          let dx = x.to_double() - cx
          let dy = y.to_double() - cy
          let spatial_distance = dx * dx + dy * dy
          let distance = color_distance +
            compactness_term * compactness_term * spatial_distance
          // Keep the earlier seed on ties, including accumulated color roundoff.
          if distance < distances[pixel] * (1.0 - 1.0e-12) {
            distances[pixel] = distance
            labels[pixel] = cluster
          }
        }
      }
    }
    let sum_x = Array::make(cluster_count, 0.0)
    let sum_y = Array::make(cluster_count, 0.0)
    let sum_l = Array::make(cluster_count, 0.0)
    let sum_a = Array::make(cluster_count, 0.0)
    let sum_b = Array::make(cluster_count, 0.0)
    let counts = Array::make(cluster_count, 0)
    for pixel in 0..<pixel_count {
      let cluster = labels[pixel]
      if cluster >= 0 {
        let x = pixel % width
        let y = pixel / width
        sum_x[cluster] += x.to_double()
        sum_y[cluster] += y.to_double()
        sum_l[cluster] += lab_l[pixel]
        sum_a[cluster] += lab_a[pixel]
        sum_b[cluster] += lab_b[pixel]
        counts[cluster] += 1
      }
    }
    let mut max_shift = 0.0
    for cluster in 0..<cluster_count {
      if counts[cluster] > 0 {
        let count = counts[cluster].to_double()
        let nx = sum_x[cluster] / count
        let ny = sum_y[cluster] / count
        let shift = image_abs(nx - center_x[cluster]) +
          image_abs(ny - center_y[cluster]) +
          image_abs(sum_l[cluster] / count - center_l[cluster]) +
          image_abs(sum_a[cluster] / count - center_a[cluster]) +
          image_abs(sum_b[cluster] / count - center_b[cluster])
        if shift > max_shift {
          max_shift = shift
        }
        center_x[cluster] = nx
        center_y[cluster] = ny
        center_l[cluster] = sum_l[cluster] / count
        center_a[cluster] = sum_a[cluster] / count
        center_b[cluster] = sum_b[cluster] / count
      }
    }
    if iteration > 0 && max_shift < 1.0e-3 {
      break
    }
  }
  for pixel in 0..<pixel_count {
    if labels[pixel] < 0 {
      let x = pixel % width
      let y = pixel / width
      let mut best_cluster = 0
      let mut best_distance = 1.0e300
      for cluster in 0..<cluster_count {
        let dx = x.to_double() - center_x[cluster]
        let dy = y.to_double() - center_y[cluster]
        let distance = dx * dx + dy * dy
        if distance < best_distance {
          best_distance = distance
          best_cluster = cluster
        }
      }
      labels[pixel] = best_cluster
    }
  }
  relabel_connected_components(
    labels,
    width,
    height,
    enforce_connectivity,
    min_area=pixel_count / cluster_count / 2,
  )
}

///|
/// Link each pixel to the nearest higher-density neighbor within max_dist.
/// Distances combine spatial coordinates and ratio-scaled colors.
pub fn quickshift_segmentation(
  image : Image,
  kernel_size~ : Int32 = 4,
  max_dist~ : Double = 200.0,
  ratio~ : Double = 0.2,
  sigma~ : Double = 0.0,
  convert_to_lab~ : Bool = true,
  seed~ : UInt64 = 1UL,
) -> Segments raise @lime.LimeError {
  guard kernel_size > 0 else {
    raise @lime.LimeError::InvalidInput("kernel_size must be positive")
  }
  guard max_dist.is_finite() && max_dist > 0.0 else {
    raise @lime.LimeError::InvalidInput("max_dist must be finite and positive")
  }
  guard ratio.is_finite() && ratio > 0.0 else {
    raise @lime.LimeError::InvalidInput("ratio must be finite and positive")
  }
  guard sigma.is_finite() && sigma >= 0.0 else {
    raise @lime.LimeError::InvalidInput("sigma must be finite and non-negative")
  }
  let rgb = image.to_rgb()
  let prepared = if sigma > 0.0 {
    gaussian_blur_rgb(rgb, sigma)
  } else {
    rgb.copy()
  }
  let width = prepared.width
  let height = prepared.height
  let pixel_count = width * height
  let (lab_l, lab_a, lab_b) = image_lab_pixels(prepared, convert_to_lab)
  let rng = @random.Rng::new(seed)
  let scale = ratio * ratio
  let bandwidth = kernel_size.to_double()
  let factor = -0.5 / (bandwidth * bandwidth)
  let density = Array::make(pixel_count, 0.0)
  let extent = if width > height { width } else { height }
  let radius = if kernel_size > extent / 3 { extent } else { 3 * kernel_size }
  let neg_kernel = -radius
  let kernel_limit = radius + 1
  for y in 0..<height {
    for x in 0..<width {
      let center = y * width + x
      let mut total = 0.0
      for dy in neg_kernel..<kernel_limit {
        let ny = y + dy
        if ny < 0 || ny >= height {
          continue
        }
        for dx in neg_kernel..<kernel_limit {
          let nx = x + dx
          if nx < 0 || nx >= width {
            continue
          }
          let other = ny * width + nx
          let dl = lab_l[center] - lab_l[other]
          let da = lab_a[center] - lab_a[other]
          let db = lab_b[center] - lab_b[other]
          let color_d2 = dl * dl + da * da + db * db
          let spatial_d2 = (dx * dx + dy * dy).to_double()
          total += @math.exp(factor * (spatial_d2 + scale * color_d2))
        }
      }
      density[center] = total + 0.00001 * rng.next_normal()
    }
  }
  let parent = Array::make(pixel_count, -1)
  for y in 0..<height {
    for x in 0..<width {
      let center = y * width + x
      let mut best_neighbor = -1
      let mut nearest = max_dist * max_dist
      for dy in neg_kernel..<kernel_limit {
        let ny = y + dy
        if ny < 0 || ny >= height {
          continue
        }
        for dx in neg_kernel..<kernel_limit {
          let nx = x + dx
          if nx < 0 || nx >= width || (dx == 0 && dy == 0) {
            continue
          }
          let other = ny * width + nx
          let dl = lab_l[center] - lab_l[other]
          let da = lab_a[center] - lab_a[other]
          let db = lab_b[center] - lab_b[other]
          let distance = (dx * dx + dy * dy).to_double() +
            scale * (dl * dl + da * da + db * db)
          if density[other] > density[center] &&
            distance <= nearest &&
            (best_neighbor < 0 || distance < nearest) {
            nearest = distance
            best_neighbor = other
          }
        }
      }
      parent[center] = best_neighbor
    }
  }
  let root_of = Array::make(pixel_count, -1)
  for start in 0..<pixel_count {
    if root_of[start] >= 0 {
      continue
    }
    let path : Array[Int32] = []
    let mut current = start
    while current >= 0 && root_of[current] < 0 {
      path.push(current)
      current = parent[current]
    }
    let resolved = if current >= 0 {
      root_of[current]
    } else {
      path[path.length() - 1]
    }
    let final_root = if resolved >= 0 {
      resolved
    } else {
      path[path.length() - 1]
    }
    for i in 0..<path.length() {
      root_of[path[i]] = final_root
    }
    if final_root >= 0 {
      root_of[final_root] = final_root
    }
  }
  relabel_connected_components(root_of, width, height, false)
}
