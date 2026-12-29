# Third-Party Notices

MoonLIME is a pure MoonBit reimplementation based on the algorithms and public
behavior of **LIME** (Local Interpretable Model-agnostic Explanations) by
Marco Tulio Ribeiro:

- Upstream repository: https://github.com/marcotcr/lime
- Referenced source snapshot: `fd7eb2e6f760619c29fca0187c07b82157601b32` (v0.2.0.1)
- Upstream license: BSD-2-Clause

The upstream copyright and license are retained below and in
[`LICENSE`](LICENSE). No Python source code from upstream is executed or
distributed by this project; upstream behavior was studied and reimplemented in
MoonBit with documented adaptations in
[README](README.md#测试与兼容性).

```text
Copyright (c) 2016, Marco Tulio Correia Ribeiro
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

MoonLIME itself is distributed under the BSD-2-Clause license in
[`LICENSE`](LICENSE). The library uses the MoonBit standard library and the two MoonBit packages listed below. The benchmark executable also uses moonbitlang/core/bench.

## Dependencies and test data

- [moonbit-community/ucd 0.5.2](https://mooncakes.io/docs/moonbit-community/ucd), Apache-2.0, uses Unicode 16.0 data. See [Unicode terms](https://www.unicode.org/license.txt).
- [moonbitlang/regexp 0.3.7](https://github.com/moonbitlang/regexp.mbt), Apache-2.0. Both dependencies are imported as packages. [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
- [R. A. Fisher, Iris (1936), UCI Machine Learning Repository](https://doi.org/10.24432/C56C76), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [scikit-learn 1.5.2 CSV](https://github.com/scikit-learn/scikit-learn/blob/1.5.2/sklearn/datasets/data/iris.csv) was converted into MoonBit arrays for examples and tests. Its SHA-256 is f13ffa8fdd56fd8e6c8d16d4081a3fbd3114bcd0aae4256c43205169cd9d1449.
- Iris expected labels and text indexing fixtures are adapted from [LIME tests](https://github.com/marcotcr/lime/tree/fd7eb2e6f760619c29fca0187c07b82157601b32/lime/tests) under the BSD terms above.

## Segmentation fixtures

The Chelsea sample in src/image/pixel_test.mbt is subsampled from scikit-image 0.25.0, photographed by Stefan van der Walt (CC0). Reference labels are static outputs from scikit-image. See [Chelsea](https://scikit-image.org/docs/0.25.x/api/skimage.data.html#skimage.data.chelsea). The categorical fixture in src/tabular/explainer_test.mbt adapts LIME test_lime_tabular.py under the upstream BSD-2-Clause notice above.
