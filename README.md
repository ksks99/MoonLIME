# MoonLIME

MoonLIME 把 [LIME](https://github.com/marcotcr/lime) 的局部模型解释算法移植到 MoonBit。用批量预测函数接入模型，就能查看哪些词、表格字段或图像区域影响了这次预测。表格和时序解释还需要背景数据。MoonLIME 在样本附近生成扰动，按相似度加权拟合线性模型。权重描述本次预测附近的变化，不代表因果关系。

[安装与运行](#安装与运行) · [使用示例](#使用示例) · [解释效果](#解释效果) · [测试与兼容性](#测试与兼容性)

## 核心功能

- **表格与时序**　解释分类和回归结果，支持连续列、类别列、稀疏行和多时间步输入。
- **文本**　按词或字符分析预测分数，支持自定义分词、重复词联动和原文高亮。
- **图像**　用 Quickshift、SLIC 或 Felzenszwalb 划分区域，查看哪些区域推高或拉低了目标类别的分数。
- **样本选择**　用 SP-LIME 从一批解释中挑出一组覆盖重要特征的代表样本。

## 安装与运行

安装 [MoonBit 工具链](https://www.moonbitlang.com/download/)，用 `moon version --all` 确认 `moonc` 为 `1.0.0-rc3` 或以上。以下命令在 Windows 上用 rc3 验证，默认后端为 Wasm。

库和示例均用 MoonBit 编写，文本解释复用社区的 [ucd](https://mooncakes.io/docs/moonbit-community/ucd) 和 [regexp](https://mooncakes.io/docs/moonbitlang/regexp)。在其他 MoonBit 项目中，可运行 `moon add ksks99/moonlime@0.1.0` 安装本库。要从源码运行示例，请在仓库根目录执行以下命令，最后一条会输出表格和中文文本的解释结果。

```sh
moon update
moon build
moon check
moon test
moon run src/cmd/main
```

## 解释效果

**鸢尾花分类**　用 Iris 数据中的 120 条样本训练最近质心分类器。在第一条留出样本上，花瓣长度对山鸢尾类别的局部贡献最大。图中长度单位为厘米。

![山鸢尾分类的四个特征贡献](docs/assets/iris.svg)

**中文短评**　用八条手工短评训练朴素贝叶斯模型。输入“剧情 精彩 表演 自然 节奏 拖沓”时，“精彩”和“自然”推高正面分数，“拖沓”拉低分数。空格表示分词边界。

![短评中六个词的局部贡献](docs/assets/review.svg)

**图像分区**　示例用红蓝通道的均值差计算暖色分数。SLIC 将合成图划分为四块，遮蔽时用黑色替换。右图绿色表示正贡献，红色表示负贡献。

![原始图像、SLIC 分区与贡献方向](docs/assets/regions.svg)

[三个示例的源码](src/examples/report) · [生成可展开的 HTML 报告](#导出解释报告)

## 使用示例

假设一个评分函数只看文本里有没有“编程”。有就给 2 分，否则给 0 分。把“我爱编程”拆成三个词交给 MoonLIME，看看它能否从预测结果中找出这个词。

在可执行包的 [moon.pkg](src/cmd/main/moon.pkg) 中导入 `"ksks99/moonlime/text"`，用 `@text` 调用。预测函数按收到的顺序为每条文本返回一个分数。

```moonbit
fn main {
  let result = @text.explain(["我", "爱", "编程"], texts => {
    texts.map(t => if t.contains("编程") { 2.0 } else { 0.0 })
  }) catch {
    _ => { println("解释失败"); return }
  }
  println("原始得分 \{result.model_score}")
  for f in result.features {
    println("\{f.label}  \{f.weight}")
  }
}
```

使用默认采样参数，输出如下。

```text
原始得分 2
编程  1.9861017002406438
我  -0.0013577537301574954
爱  -0.0010320298964039915
```

“编程”的权重接近 2，其余两个词接近 0。这里的权重来自局部拟合，所以即便评分规则只用到一个词，其他词的权重也可能有微小偏差。接入自己的模型时，保留批量回调，换掉示例中的打分规则即可。

## 接入自己的模型

预测回调按输入顺序返回结果。分类时，每条样本返回一组类别分数。例如，模型按负面、正面排列概率时，传入 `labels=[1]` 解释正面类别。回归时，每条样本返回一个有限数值。

| 输入 | 入口与参数 |
| --- | --- |
| [表格与时序](src/tabular/pkg.generated.mbti) | 用训练数据初始化 `LimeTabularExplainer` 或 `RecurrentTabularExplainer`。稀疏预测可用 `explain_sparse_batch`。 |
| [文本](src/text/pkg.generated.mbti) | `LimeTextExplainer` 支持自定义分词。用 `highlight_fragment()` 嵌入高亮片段，或用 `highlight_html()` 生成完整页面。 |
| [图像](src/image/pkg.generated.mbti) | `LimeImageExplainer` 接收灰度或 RGB 像素。解释纯色区域时，可用 `hide_color` 指定不同的遮蔽色。 |

解释前先核对原始预测。局部拟合较差时，可增加 `num_samples` 并更换种子，检查主要特征的权重方向是否稳定。稠密表格的内存用量随样本数和列数增加。

## 更多示例

| 要做的事 | 运行命令 |
| --- | --- |
| [解释表格分类结果并生成 SVG](src/examples/tabular/main.mbt) | `moon run src/examples/tabular` |
| [查看重复词在原文中的位置](src/examples/text/main.mbt) | `moon run src/examples/text` |
| [查看图像区域的贡献](src/examples/image/main.mbt) | `moon run src/examples/image` |
| [使用 LARS、自定义回归器和 SP-LIME](src/examples/advanced/main.mbt) | `moon run src/examples/advanced` |

## 导出解释报告

在 PowerShell 中运行下面的命令，打开生成的 `report.html` 查看三个案例。鼠标悬停在高亮词上可查看权重，图像下方可展开区域权重。

```powershell
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
moon run src/examples/report | Set-Content -Encoding utf8 report.html
```

## 源码结构

| 目录 | 内容 |
| --- | --- |
| [src/base](src/base)、[src/surrogate](src/surrogate) | 特征选择、局部拟合和带权回归 |
| [src/tabular](src/tabular)、[src/discretize](src/discretize) | 表格、时序和分箱 |
| [src/text](src/text)、[src/image](src/image) | 文本索引、图像分割和遮蔽 |
| [src/submodular](src/submodular) | SP-LIME 代表样本选择 |
| [src/examples](src/examples)、[src/benchmarks](src/benchmarks) | 使用示例与性能测试 |

## 测试与兼容性

在 Windows 上，Native、Wasm、Wasm GC 和 JavaScript 四个后端的 Debug 和 Release 构建均通过 121 项测试。运行 Native 测试需要系统 C 工具链，Windows 上使用 MSVC。

```sh
moon check --deny-warn
moon test --target all
moon test --target all --release
```

对照 [LIME 0.2.0.1](https://github.com/marcotcr/lime/tree/fd7eb2e6f760619c29fca0187c07b82157601b32/lime)，随机数序列和正则语法可能不同。文本位置默认按 UTF-16 码元计数，`string_position` 可取得 Unicode 码点位置。图像分割已通过[两张固定图片的像素对照](src/image/pixel_test.mbt)，其他输入可能有差异。可通过 JSON、HTML 或 SVG 导出结果。

## 许可证

[BSD-2-Clause](LICENSE) · [上游版权声明](THIRD_PARTY_NOTICES.md) · [原论文](https://arxiv.org/abs/1602.04938)
