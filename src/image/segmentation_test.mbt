///|
fn seg_invalid(run : () -> Unit raise @lime.LimeError) -> Unit raise {
  let rejected = try {
    run()
    false
  } catch {
    @lime.LimeError::InvalidInput(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
fn constant_image(
  width : Int32,
  height : Int32,
  value : Double,
) -> @image.Image raise @lime.LimeError {
  let data = Array::make(width * height * 3, 0.0)
  for i in 0..<(width * height * 3) {
    data[i] = value
  }
  @image.Image::new(width, height, 3, data)
}

///|
fn two_column_image() -> @image.Image raise @lime.LimeError {
  let pixels = [
    0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0,
    1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0,
  ]
  @image.Image::new(2, 4, 3, pixels)
}

///|
fn two_color_wide() -> @image.Image raise @lime.LimeError {
  let pixels : Array[Double] = []
  for _ in 0..<4 {
    for _ in 0..<2 {
      pixels.push(0.0)
      pixels.push(0.0)
      pixels.push(0.0)
    }
    for _ in 0..<2 {
      pixels.push(1.0)
      pixels.push(1.0)
      pixels.push(1.0)
    }
  }
  @image.Image::new(4, 4, 3, pixels)
}

///|
fn two_color_square() -> @image.Image raise @lime.LimeError {
  let pixels = [
    1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0,
    0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0,
    0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0,
  ]
  @image.Image::new(4, 4, 3, pixels)
}

///|
test "felzenszwalb graph segmentation behavior" {
  let uniform = @image.felzenszwalb_segmentation(
    constant_image(2, 2, 0.5),
    scale=1.0,
    sigma=0.0,
    min_size=1,
  )
  assert_eq(uniform.segment_count(), 1)
  assert_eq(uniform.labels, [0, 0, 0, 0])
  let split = @image.felzenszwalb_segmentation(
    two_column_image(),
    scale=0.2,
    sigma=0.0,
    min_size=1,
  )
  assert_eq(split.segment_count(), 2)
  assert_eq(split.labels[0], split.labels[2])
  assert_eq(split.labels[2], split.labels[4])
  assert_eq(split.labels[4], split.labels[6])
  assert_eq(split.labels[1], split.labels[3])
  assert_eq(split.labels[3], split.labels[5])
  assert_eq(split.labels[5], split.labels[7])
  assert_true(split.labels[0] != split.labels[1])
  let merged = @image.felzenszwalb_segmentation(
    two_column_image(),
    scale=0.2,
    sigma=0.0,
    min_size=20,
  )
  assert_eq(merged.segment_count(), 1)
  let blurred = @image.felzenszwalb_segmentation(
    two_column_image(),
    scale=1.0,
    sigma=0.8,
    min_size=1,
  )
  assert_true(blurred.segment_count() >= 1)
  seg_invalid(() => {
    ignore(@image.felzenszwalb_segmentation(two_column_image(), scale=-1.0))
  })
  seg_invalid(() => {
    ignore(@image.felzenszwalb_segmentation(two_column_image(), sigma=-1.0))
  })
  seg_invalid(() => {
    ignore(@image.felzenszwalb_segmentation(two_column_image(), min_size=0))
  })
}

///|
test "slic segmentation produces contiguous connected segments" {
  let uniform = @image.slic_segmentation(
    constant_image(4, 4, 0.5),
    n_segments=4,
    compactness=10.0,
    max_iter=10,
    sigma=0.0,
  )
  // scikit-image 0.25 merges the isolated bottom-right pixel into its upper neighbor.
  assert_eq(uniform.labels, [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 2, 2, 2, 1])
  assert_eq(uniform.labels.length(), 16)
  let wide = two_color_wide()
  let split = @image.slic_segmentation(
    wide,
    n_segments=4,
    compactness=10.0,
    max_iter=5,
    sigma=0.0,
  )
  assert_true(split.segment_count() >= 2)
  let segment_sides = Array::make(split.segment_count(), -1)
  for y in 0..<4 {
    for x in 0..<4 {
      let pixel = y * 4 + x
      let segment = split.labels[pixel]
      let side = if x < 2 { 0 } else { 1 }
      if segment_sides[segment] < 0 {
        segment_sides[segment] = side
      } else {
        assert_eq(segment_sides[segment], side)
      }
    }
  }
  assert_true(split.labels[0] != split.labels[3])
  let square = @image.slic_segmentation(
    two_color_square(),
    n_segments=4,
    compactness=20.0,
    max_iter=10,
    sigma=0.0,
  )
  assert_true(square.segment_count() >= 2)
  let disconnected = @image.slic_segmentation(
    constant_image(3, 3, 0.2),
    n_segments=3,
    compactness=5.0,
    max_iter=3,
    sigma=0.0,
    enforce_connectivity=false,
  )
  assert_true(disconnected.segment_count() >= 1)
  seg_invalid(() => {
    ignore(@image.slic_segmentation(constant_image(2, 2, 0.1), n_segments=0))
  })
  seg_invalid(() => {
    ignore(@image.slic_segmentation(constant_image(2, 2, 0.1), compactness=0.0))
  })
  seg_invalid(() => {
    ignore(@image.slic_segmentation(constant_image(2, 2, 0.1), max_iter=0))
  })
}

///|
test "quickshift segmentation separates colors and links plateaus" {
  let uniform = @image.quickshift_segmentation(
    constant_image(3, 3, 0.5),
    kernel_size=1,
    max_dist=200.0,
    ratio=0.2,
    sigma=0.0,
    convert_to_lab=true,
    seed=5UL,
  )
  assert_eq(uniform.segment_count(), 1)
  let split = @image.quickshift_segmentation(
    two_column_image(),
    kernel_size=1,
    max_dist=10.0,
    ratio=0.2,
    sigma=0.0,
    convert_to_lab=true,
    seed=5UL,
  )
  assert_eq(split.segment_count(), 2)
  assert_eq(split.labels[0], split.labels[2])
  assert_eq(split.labels[2], split.labels[4])
  assert_eq(split.labels[4], split.labels[6])
  assert_eq(split.labels[1], split.labels[3])
  assert_eq(split.labels[3], split.labels[5])
  assert_eq(split.labels[5], split.labels[7])
  assert_true(split.labels[0] != split.labels[1])
  let repeat = @image.quickshift_segmentation(
    two_column_image(),
    kernel_size=1,
    max_dist=10.0,
    ratio=0.2,
    sigma=0.0,
    convert_to_lab=true,
    seed=5UL,
  )
  assert_eq(repeat.labels, split.labels)
  seg_invalid(() => {
    ignore(@image.quickshift_segmentation(two_column_image(), kernel_size=0))
  })
  seg_invalid(() => {
    ignore(@image.quickshift_segmentation(two_column_image(), max_dist=0.0))
  })
  seg_invalid(() => {
    ignore(@image.quickshift_segmentation(two_column_image(), ratio=0.0))
  })
}

///|
test "segmentation algorithm wrapper matches direct functions" {
  let image = two_column_image()
  let quick = @image.SegmentationAlgorithm::Quickshift(
    kernel_size=1,
    max_dist=200.0,
    ratio=0.2,
    seed=5UL,
  )
  let quick_labels = quick.apply(image).labels
  assert_eq(
    quick_labels,
    @image.quickshift_segmentation(
      image,
      kernel_size=1,
      max_dist=200.0,
      ratio=0.2,
      seed=5UL,
    ).labels,
  )
  let slic = @image.SegmentationAlgorithm::Slic(
    n_segments=2,
    compactness=10.0,
    max_iter=5,
    sigma=0.0,
  )
  assert_true(
    slic.apply(image).segment_count() >=
    @image.slic_segmentation(
      image,
      n_segments=2,
      compactness=10.0,
      max_iter=5,
      sigma=0.0,
    ).segment_count(),
  )
  let felzenszwalb = @image.SegmentationAlgorithm::Felzenszwalb(
    scale=0.2,
    sigma=0.0,
    min_size=1,
  )
  assert_eq(
    felzenszwalb.apply(image).labels,
    @image.felzenszwalb_segmentation(image, scale=0.2, sigma=0.0, min_size=1).labels,
  )
  let gray = @image.Image::new(2, 1, 1, [0.0, 1.0])
  assert_true(
    @image.felzenszwalb_segmentation(gray, scale=0.2, sigma=0.0, min_size=1).segment_count() ==
    2,
  )
}

///|
test "default explainer uses quickshift and distance bounds affect spatial links" {
  let image = constant_image(3, 3, 0.5)
  let separated = @image.quickshift_segmentation(image, max_dist=0.5)
  assert_eq(separated.segment_count(), 9)
  let result = @image.LimeImageExplainer::new(seed=7UL).explain_instance(
    image,
    rows => rows.map(_ => [0.2, 0.8]),
    num_samples=20,
  )
  assert_eq(
    result.segments.labels,
    @image.quickshift_segmentation(image, seed=7UL).labels,
  )
  assert_eq(result.segments.segment_count(), 1)
}

///|
test "three segmenters recover a known high contrast edge without merging across it" {
  let pixels = Array::makei(16 * 16 * 3, i => {
    if i / 3 % 16 < 8 {
      0.0
    } else {
      1.0
    }
  })
  let img = @image.Image::new(16, 16, 3, pixels)
  for
    seg in [
      @image.slic_segmentation(img, n_segments=4, compactness=0.1, sigma=0.0),
      @image.felzenszwalb_segmentation(img, scale=1.0, sigma=0.0, min_size=2),
      @image.quickshift_segmentation(
        img,
        kernel_size=2,
        max_dist=4.0,
        ratio=10.0,
        sigma=0.0,
        convert_to_lab=false,
        seed=7UL,
      ),
    ] {
    let mut edges = 0
    for y in 0..<16 {
      if seg.labels[y * 16 + 7] != seg.labels[y * 16 + 8] {
        edges += 1
      }
    }
    assert_eq(edges, 16)
    for i in 0..<256 {
      if i % 16 < 8 {
        for j in 0..<256 {
          if j % 16 >= 8 {
            assert_true(seg.labels[i] != seg.labels[j])
          }
        }
      }
    }
  }
}
