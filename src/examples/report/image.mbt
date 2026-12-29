///|
// A transparent baseline classifier: estimate how much warmer than blue
// the image is. Black occlusion changes even a uniform superpixel.
fn colors() -> @image.ImageExplanation raise @lime.LimeError {
  let pixels = []
  for y in 0..<8 {
    for x in 0..<8 {
      let warm = x < 4
      let level = if y < 4 { 1.0 } else { 0.65 }
      pixels.push(if warm { level } else { 0.15 })
      pixels.push(0.28)
      pixels.push(if warm { 0.12 } else { level })
    }
  }
  let img = @image.Image::new(8, 8, 3, pixels)
  let model = @image.LimeImageExplainer::new(seed=11UL)
  model.explain_instance(
    img,
    images => {
      images.map(im => {
        let mut score = 0.0
        let area = im.width * im.height
        for j in 0..<area {
          score += im.data[3 * j] - im.data[3 * j + 2]
        }
        let p = 0.5 + score / (2.0 * area.to_double())
        [p, 1.0 - p]
      })
    },
    labels=[0],
    top_labels=0,
    num_features=4,
    num_samples=256,
    hide_color=Some([0.0, 0.0, 0.0]),
    segmentation_fn=Some(im => @image.slic_segmentation(im, n_segments=4)),
  )
}

///|
fn panels(result : @image.ImageExplanation) -> String raise @lime.LimeError {
  let (_, mask) = result.get_image_and_mask(
    0,
    positive_only=false,
    negative_only=false,
    num_features=4,
  )
  let parts = [
    (
      #|<svg xmlns="http://www.w3.org/2000/svg" width="640" height="224" viewBox="0 0 640 224" role="img"><title>色块图像、分区和对暖色分数的贡献</title><rect width="640" height="224" fill="white"/>
    ),
  ]
  let palette = ["#687ac6", "#dea544", "#63a4aa", "#a27db0"]
  for panel in 0..<3 {
    let left = 24 + panel * 216
    let title = ["原始图像", "SLIC 分区", "暖色分数贡献"][panel]
    parts.push(
      (
        $|<text x="\{left}" y="24" font-size="15" fill="#173450">\{title}</text>
      ),
    )
    for i in 0..<64 {
      let x = left + i % 8 * 20
      let y = 40 + i / 8 * 20
      let rgb = result.image.data
      let color = if panel == 0 {
        "rgb(\{(rgb[i*3]*255.0).to_int()},\{(rgb[i*3+1]*255.0).to_int()},\{(rgb[i*3+2]*255.0).to_int()})"
      } else if panel == 1 {
        palette[result.segments.labels[i] % 4]
      } else if mask.data[i] > 0 {
        "#2e7d32"
      } else if mask.data[i] < 0 {
        "#c62828"
      } else {
        "#eeeeee"
      }
      parts.push(
        (
          $|<rect x="\{x}" y="\{y}" width="20" height="20" fill="\{color}"/>
        ),
      )
    }
  }
  parts.push("</svg>")
  parts.join("")
}
