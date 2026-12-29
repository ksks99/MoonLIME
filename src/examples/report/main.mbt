///|
fn report() -> String raise @lime.LimeError {
  let iris = iris_result()
  let review = review_result()
  let image = colors()
  let iris_chart = iris.as_svg(label=0)
  let words = review.highlight_fragment(label=1)
  let text_chart = review.as_svg(label=1)
  let regions = panels(image)
  let values = image.explanation.as_svg(label=0)
  [
    (
      #|<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MoonLIME · 三个局部解释</title>
      #|<style>body{max-width:720px;margin:4vh auto;padding:0 20px;background:#f3f6fa;color:#16344a;font:16px/1.7 system-ui}section{background:white;border-radius:16px;margin:20px 0;padding:24px}h2{margin:0;font-size:21px}svg{max-width:100%;height:auto}summary{cursor:pointer}p{margin:10px 0}mark{padding:2px 3px;border-radius:4px}mark.pos{background:#d7f4df;color:#18482c}mark.neg{background:#ffe0dc;color:#8a2820}.lime-text{margin:16px 0}</style></head><body>
      #|<h1>MoonLIME</h1><p>绿色表示推高目标分数，红色表示拉低。权重来自当前样本附近的线性拟合。</p>
      #|<section><h2>01　哪些测量值支持山鸢尾分类？</h2><p>最近质心模型用 120 条样本训练。留出的第一朵花，萼片长宽为 5.1 和 3.5 cm，花瓣长宽为 1.4 和 0.2 cm。</p>
    ),
    iris_chart,
    "</section><section><h2>02　短评里有哪些相反的意见？</h2><p>用八条手工短评训练朴素贝叶斯模型，目标为正面类别。</p>",
    words,
    text_chart,
    "</section><section><h2>03　哪些区域影响暖色分数？</h2><p>用红、蓝通道的均值差打分。将分区替换为黑色，再比较预测变化。</p>",
    regions,
    "<details><summary>查看区域权重</summary>",
    values,
    "</details></section></body></html>",
  ].join("")
}

///|
fn main {
  let html = report() catch { _ => abort("report generation failed") }
  println(html)
}
