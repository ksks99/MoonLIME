///|
fn image_abs(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
fn image_close(
  actual : Double,
  expected : Double,
  tolerance : Double,
) -> Unit raise {
  assert_true(image_abs(actual - expected) <= tolerance)
}

///|
fn image_invalid(run : () -> Unit raise @lime.LimeError) -> Unit raise {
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
fn image_sigmoid(value : Double) -> Double {
  0.5 + 0.5 * (value / (1.0 + image_abs(value)))
}

///|
fn sample_image() -> @image.Image raise @lime.LimeError {
  @image.Image::new(2, 2, 3, [
    0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
  ])
}

///|
test "image and segment constructors" {
  let gray = @image.Image::new(2, 1, 1, [1.0, 2.0])
  let rgb = gray.to_rgb()
  assert_eq(rgb.channels, 3)
  assert_eq(rgb.data, [1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
  image_invalid(() => ignore(@image.Image::new(0, 1, 3, [])))
  image_invalid(() => ignore(@image.Image::new(1, 1, 2, [0.0, 0.0])))
  image_invalid(() => ignore(@image.Image::new(1, 1, 1, [0.0, 1.0])))
  image_invalid(() => ignore(@image.Image::new(1, 1, 1, [0.0 / 0.0])))
  let grid = @image.Segments::grid(2, 2, 2, 2)
  assert_eq(grid.segment_count(), 4)
  assert_eq(grid.labels, [0, 1, 2, 3])
  image_invalid(() => ignore(@image.Segments::new(1, 1, [0, 1])))
  image_invalid(() => ignore(@image.Segments::new(2, 1, [1, 1])))
  image_invalid(() => ignore(@image.Segments::new(2, 1, [0, 2])))
  image_invalid(() => ignore(@image.Segments::grid(2, 2, 3, 2)))
}

///|
test "image explainer batching, masks, repeats and metrics" {
  let image = sample_image()
  let image_before = image.data.copy()
  let segments = @image.Segments::new(2, 2, [0, 0, 1, 1])
  let explainer = @image.LimeImageExplainer::new(seed=11UL)
  let batch_sizes : Array[Int32] = []
  let predict = fn(
    images : Array[@image.Image],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !images.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    batch_sizes.push(images.length())
    images.map(img => {
      let probability = image_sigmoid(2.0 * img.data[3] - 1.0)
      [1.0 - probability, probability]
    })
  }
  let exp = explainer.explain_instance(
    image,
    predict,
    labels=[1],
    top_labels=0,
    num_features=2,
    num_samples=20,
    batch_size=7,
    segmentation_fn=Some(_ => segments),
  )
  assert_eq(batch_sizes, [7, 7, 6])
  assert_eq(exp.image.channels, 3)
  assert_eq(exp.segments.segment_count(), 2)
  assert_eq(exp.available_labels(), [1])
  assert_eq(exp.explanation.explanations[0].features.length(), 2)
  image_close(
    exp.explanation.predictions[1],
    image_sigmoid(2.0 * image.data[3] - 1.0),
    1.0e-12,
  )
  assert_eq(exp.to_json(), exp.explanation.to_json())
  let listed = exp.as_list(label=1)
  assert_eq(listed.length(), 2)
  assert_true(listed[0].1 > listed[1].1 || listed[0].1 > 0.0)
  let (highlighted, mask) = exp.get_image_and_mask(
    1,
    positive_only=true,
    negative_only=false,
    hide_rest=true,
    num_features=1,
    min_weight=0.01,
  )
  assert_eq(mask.data, [1, 1, 0, 0])
  for pixel in 0..<2 {
    for channel in 0..<3 {
      image_close(
        highlighted.data[pixel * 3 + channel],
        image.data[pixel * 3 + channel],
        0.0,
      )
    }
  }
  for index in 6..<12 {
    image_close(highlighted.data[index], 0.0, 0.0)
  }
  let (_, signed_mask) = exp.get_image_and_mask(
    1,
    positive_only=false,
    negative_only=false,
    hide_rest=false,
    num_features=2,
    min_weight=0.0,
  )
  assert_eq(signed_mask.data[0], 1)
  assert_eq(signed_mask.data[1], 1)
  assert_eq(signed_mask.width, 2)
  assert_eq(signed_mask.height, 2)
  image_invalid(() => {
    ignore(exp.get_image_and_mask(1, positive_only=true, negative_only=true))
  })
  image_invalid(() => ignore(exp.get_image_and_mask(7)))
  let again = explainer.explain_instance(
    image,
    predict,
    labels=[1],
    top_labels=0,
    num_features=2,
    num_samples=20,
    batch_size=7,
    segmentation_fn=Some(_ => segments),
  )
  for i in 0..<2 {
    assert_eq(
      again.explanation.explanations[0].features[i].index,
      exp.explanation.explanations[0].features[i].index,
    )
    image_close(
      again.explanation.explanations[0].features[i].weight,
      exp.explanation.explanations[0].features[i].weight,
      0.0,
    )
  }
  for
    metric in [
      @image.ImageDistanceMetric::Cosine,
      @image.ImageDistanceMetric::Euclidean,
      @image.ImageDistanceMetric::Manhattan,
    ] {
    let metric_exp = explainer.explain_instance(
      image,
      predict,
      labels=[1],
      top_labels=0,
      num_features=2,
      num_samples=10,
      batch_size=4,
      segmentation_fn=Some(_ => segments),
      distance_metric=metric,
    )
    assert_eq(metric_exp.explanation.explanations[0].features.length(), 2)
  }
  assert_eq(image.data, image_before)
}

///|
test "image explicit grid segmentation, grayscale, hide color and top labels" {
  let gray = @image.Image::new(2, 1, 1, [1.0, 2.0])
  let explainer = @image.LimeImageExplainer::new(seed=4UL)
  let saw_rgb = [false]
  let predict = fn(
    images : Array[@image.Image],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !images.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    if images[0].channels == 3 {
      saw_rgb[0] = true
    }
    images.map(img => {
      let mut sum = 0.0
      for value in img.data {
        sum += value
      }
      let probability = image_sigmoid(0.1 * sum)
      [1.0 - probability, probability]
    })
  }
  let exp = explainer.explain_instance(
    gray,
    predict,
    segmentation_fn=Some(_ => @image.Segments::grid(2, 1, 1, 2)),
    labels=[1],
    top_labels=0,
    num_features=2,
    num_samples=8,
    batch_size=3,
  )
  assert_true(saw_rgb[0])
  assert_eq(exp.image.channels, 3)
  assert_eq(exp.segments.segment_count(), 2)
  assert_eq(exp.explanation.explanations[0].features.length(), 2)
  let three_class = fn(
    images : Array[@image.Image],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !images.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    images.map(_ => [0.1, 0.2, 0.7])
  }
  let top_exp = explainer.explain_instance(
    sample_image(),
    three_class,
    top_labels=2,
    num_features=2,
    num_samples=8,
    batch_size=4,
    hide_color=Some([0.0, 0.0, 0.0]),
    segmentation_fn=Some(_ => @image.Segments::new(2, 2, [0, 1, 2, 3])),
  )
  assert_eq(top_exp.available_labels(), [2, 1])
  assert_eq(top_exp.explanation.class_names, ["0", "1", "2"])
  assert_eq(top_exp.explanation.predictions, [0.1, 0.2, 0.7])
  image_invalid(() => {
    ignore(
      explainer.explain_instance(
        sample_image(),
        three_class,
        top_labels=0,
        labels=[1],
        num_features=1,
        num_samples=4,
        batch_size=2,
        hide_color=Some([0.0, 0.0]),
      ),
    )
  })
  image_invalid(() => {
    ignore(
      explainer.explain_instance(
        sample_image(),
        three_class,
        num_features=1,
        num_samples=4,
        batch_size=2,
        segmentation_fn=Some(_ => @image.Segments::new(1, 1, [0])),
      ),
    )
  })
}

///|
test "image explainer validation and prediction failure" {
  let image = sample_image()
  let segments = @image.Segments::new(2, 2, [0, 0, 1, 1])
  let explainer = @image.LimeImageExplainer::new(seed=1UL)
  let predict = fn(
    images : Array[@image.Image],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !images.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    images.map(_ => [0.4, 0.6])
  }
  image_invalid(() => {
    ignore(
      explainer.explain_instance(
        image,
        predict,
        num_features=0,
        num_samples=4,
        batch_size=2,
        segmentation_fn=Some(_ => segments),
      ),
    )
  })
  image_invalid(() => {
    ignore(
      explainer.explain_instance(
        image,
        predict,
        num_features=1,
        num_samples=1,
        batch_size=2,
        segmentation_fn=Some(_ => segments),
      ),
    )
  })
  image_invalid(() => {
    ignore(
      explainer.explain_instance(
        image,
        predict,
        num_features=1,
        num_samples=4,
        batch_size=0,
        segmentation_fn=Some(_ => segments),
      ),
    )
  })
  image_invalid(() => {
    ignore(
      explainer.explain_instance(
        image,
        images => images.map(_ => [0.5]),
        labels=[1],
        top_labels=0,
        num_features=1,
        num_samples=4,
        batch_size=2,
        segmentation_fn=Some(_ => segments),
      ),
    )
  })
  image_invalid(() => {
    ignore(
      explainer.explain_instance(
        image,
        images => images.map(_ => [0.0 / 0.0, 1.0]),
        labels=[1],
        top_labels=0,
        num_features=1,
        num_samples=4,
        batch_size=2,
        segmentation_fn=Some(_ => segments),
      ),
    )
  })
  let failing = fn(
    _images : Array[@image.Image],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    raise @lime.LimeError::PredictionFailed("boom")
  }
  let caught = try {
    ignore(
      explainer.explain_instance(
        image,
        failing,
        labels=[1],
        top_labels=0,
        num_features=1,
        num_samples=4,
        batch_size=2,
        segmentation_fn=Some(_ => segments),
      ),
    )
    None
  } catch {
    @lime.LimeError::PredictionFailed(message) => Some(message)
    _ => None
  }
  assert_true(caught is Some("boom"))
  image_invalid(() => ignore(@image.LimeImageExplainer::new(kernel_width=0.0)))
}

///|
test "image explanation svg export" {
  let image = sample_image()
  let segments = @image.Segments::new(2, 2, [0, 0, 1, 1])
  let explainer = @image.LimeImageExplainer::new(seed=9UL)
  let predict = fn(
    images : Array[@image.Image],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !images.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    images.map(_ => [0.3, 0.7])
  }
  let exp = explainer.explain_instance(
    image,
    predict,
    labels=[1],
    top_labels=0,
    num_features=2,
    num_samples=8,
    batch_size=4,
    segmentation_fn=Some(_ => segments),
  )
  let svg = exp.as_svg(
    label=1,
    cell_size=4,
    positive_only=false,
    negative_only=false,
    hide_rest=false,
    num_features=2,
    min_weight=0.0,
  )
  assert_true(svg.contains("<svg"))
  assert_true(svg.contains("width=\"8\""))
  assert_true(svg.contains("rgb("))
  assert_true(svg.contains("</svg>"))
  image_invalid(() => ignore(exp.as_svg(label=1, cell_size=0)))
}

///|
test "standalone image masks match predictions including final partial batch" {
  let model = @image.LimeImageExplainer::new(seed=7UL)
  let a = @image.Image::new(2, 1, 1, [1.0, 2.0])
  let b = @image.Image::new(2, 1, 1, [0.0, 0.0])
  let seg = @image.Segments::grid(2, 1, 1, 2)
  let batches = []
  let (masks, values) = model.data_labels(
    a,
    b,
    seg,
    images => {
      batches.push(images.length())
      images.map(x => [x.data[0] + x.data[3]])
    },
    num_samples=7,
    batch_size=3,
  )
  assert_eq(batches, [3, 3, 1])
  assert_eq(masks[0], [1.0, 1.0])
  for i in 0..<7 {
    assert_eq(values[i][0], masks[i][0] + 2.0 * masks[i][1])
  }
}

///|
test "image neighborhoods reject malformed callbacks before indexing" {
  let x = @image.Image::new(1, 1, 1, [0.0])
  let bad : @image.Segments = { width: 1, height: 1, count: 1, labels: [1], }
  let model = @image.LimeImageExplainer::new()
  image_invalid(() => ignore(model.data_labels(x, x, bad, _ => [])))
  image_invalid(() => {
    ignore(model.explain_instance(x, _ => [], segmentation_fn=Some(_ => bad)))
  })
  image_invalid(() => ignore(@image.Segments::new(1, 1, [2147483647])))
}

///|
test "progress reports completed prediction rows and includes partial batch" {
  let img = @image.Image::new(1, 1, 1, [0.4])
  let model = @image.LimeImageExplainer::new()
  let seen = []
  ignore(
    model.explain_instance(
      img,
      rows => rows.map(_ => [0.3, 0.7]),
      num_samples=7,
      batch_size=3,
      random_seed=Some(9UL),
      on_progress=Some((n, total) => seen.push((n, total))),
    ),
  )
  assert_eq(seen, [(3, 7), (6, 7), (7, 7)])
}
