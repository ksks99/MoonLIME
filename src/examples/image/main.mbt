///|
fn main {
  let pixels = [
    1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0,
    0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0,
    0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0,
  ]
  let image = @img.Image::new(4, 4, 3, pixels) catch {
    _ => abort("invalid image")
  }
  let segments = @img.slic_segmentation(
    image,
    n_segments=4,
    compactness=10.0,
    max_iter=5,
    sigma=0.0,
  ) catch {
    _ => abort("segmentation failed")
  }
  let explainer = @img.LimeImageExplainer::new(seed=11UL) catch {
    _ => abort("failed to build image explainer")
  }
  let predict = fn(
    images : Array[@img.Image],
  ) -> Array[Array[Double]] raise @lime.LimeError {
    guard !images.is_empty() else {
      raise @lime.LimeError::InvalidInput("empty batch")
    }
    images.map(img => {
      let mut red = 0.0
      let mut blue = 0.0
      for pixel in 0..<(img.width * img.height) {
        red += img.data[pixel * 3]
        blue += img.data[pixel * 3 + 2]
      }
      let total = img.width * img.height
      let probability = 0.5 + 0.5 * (red - blue) / total.to_double()
      [probability, 1.0 - probability]
    })
  }
  let explanation = explainer.explain_instance(
    image,
    predict,
    hide_color=Some([0.0, 0.0, 0.0]),
    labels=[0],
    top_labels=0,
    num_features=4,
    num_samples=60,
    batch_size=8,
    segmentation_fn=Some(_ => segments),
  ) catch {
    _ => abort("image explanation failed")
  }
  println("Image segments: \{segments.segment_count()}")
  let listed = explanation.as_list(label=0) catch {
    _ => abort("example export failed")
  }
  for pair in listed {
    println("  \{pair.0}: \{pair.1}")
  }
  let (_, mask) = explanation.get_image_and_mask(
    0,
    positive_only=false,
    negative_only=false,
    hide_rest=false,
    num_features=2,
  ) catch {
    _ => abort("mask generation failed")
  }
  println("Mask length: \{mask.data.length()}")
  let svg = explanation.as_svg(
    label=0,
    cell_size=4,
    positive_only=false,
    negative_only=false,
    num_features=2,
  ) catch {
    _ => abort("example export failed")
  }
  println("SVG length: \{svg.length()}")
}
