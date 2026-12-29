///|
// Adapted from LIME test_discretize.py, test_feature_names_1 (BSD-2-Clause).
test "upstream Iris Quartile bin labels" {
  let (x, y) = iris_fixture()
  let bins = @discretize.Discretizer::new(
    x,
    kind=@discretize.Quartile,
    feature_names=[
      "sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)",
    ],
    labels=y,
    seed=10UL,
  ).bin_names()
  let expected : Array[Array[String]] = [
    [
      "sepal length (cm) <= 5.10", "5.10 < sepal length (cm) <= 5.80", "5.80 < sepal length (cm) <= 6.40",
      "sepal length (cm) > 6.40",
    ],
    [
      "sepal width (cm) <= 2.80", "2.80 < sepal width (cm) <= 3.00", "3.00 < sepal width (cm) <= 3.30",
      "sepal width (cm) > 3.30",
    ],
    [
      "petal length (cm) <= 1.60", "1.60 < petal length (cm) <= 4.35", "4.35 < petal length (cm) <= 5.10",
      "petal length (cm) > 5.10",
    ],
    [
      "petal width (cm) <= 0.30", "0.30 < petal width (cm) <= 1.30", "1.30 < petal width (cm) <= 1.80",
      "petal width (cm) > 1.80",
    ],
  ]
  for i in 0..<4 {
    assert_eq(bins[i], expected[i])
  }
}

///|
// Adapted from LIME test_discretize.py, test_feature_names_2 (BSD-2-Clause).
test "upstream Iris Decile bin labels" {
  let (x, y) = iris_fixture()
  let bins = @discretize.Discretizer::new(
    x,
    kind=@discretize.Decile,
    feature_names=[
      "sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)",
    ],
    labels=y,
    seed=10UL,
  ).bin_names()
  let expected : Array[Array[String]] = [
    [
      "sepal length (cm) <= 4.80", "4.80 < sepal length (cm) <= 5.00", "5.00 < sepal length (cm) <= 5.27",
      "5.27 < sepal length (cm) <= 5.60", "5.60 < sepal length (cm) <= 5.80", "5.80 < sepal length (cm) <= 6.10",
      "6.10 < sepal length (cm) <= 6.30", "6.30 < sepal length (cm) <= 6.52", "6.52 < sepal length (cm) <= 6.90",
      "sepal length (cm) > 6.90",
    ],
    [
      "sepal width (cm) <= 2.50", "2.50 < sepal width (cm) <= 2.70", "2.70 < sepal width (cm) <= 2.80",
      "2.80 < sepal width (cm) <= 3.00", "3.00 < sepal width (cm) <= 3.10", "3.10 < sepal width (cm) <= 3.20",
      "3.20 < sepal width (cm) <= 3.40", "3.40 < sepal width (cm) <= 3.61", "sepal width (cm) > 3.61",
    ],
    [
      "petal length (cm) <= 1.40", "1.40 < petal length (cm) <= 1.50", "1.50 < petal length (cm) <= 1.70",
      "1.70 < petal length (cm) <= 3.90", "3.90 < petal length (cm) <= 4.35", "4.35 < petal length (cm) <= 4.64",
      "4.64 < petal length (cm) <= 5.00", "5.00 < petal length (cm) <= 5.32", "5.32 < petal length (cm) <= 5.80",
      "petal length (cm) > 5.80",
    ],
    [
      "petal width (cm) <= 0.20", "0.20 < petal width (cm) <= 0.40", "0.40 < petal width (cm) <= 1.16",
      "1.16 < petal width (cm) <= 1.30", "1.30 < petal width (cm) <= 1.50", "1.50 < petal width (cm) <= 1.80",
      "1.80 < petal width (cm) <= 1.90", "1.90 < petal width (cm) <= 2.20", "petal width (cm) > 2.20",
    ],
  ]
  for i in 0..<4 {
    assert_eq(bins[i], expected[i])
  }
}

///|
// Adapted from LIME test_discretize.py, test_feature_names_3 (BSD-2-Clause).
test "upstream Iris Entropy bin labels" {
  let (x, y) = iris_fixture()
  let bins = @discretize.Discretizer::new(
    x,
    kind=@discretize.Entropy,
    feature_names=[
      "sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)",
    ],
    labels=y,
    seed=10UL,
  ).bin_names()
  let expected : Array[Array[String]] = [
    [
      "sepal length (cm) <= 4.85", "4.85 < sepal length (cm) <= 5.45", "5.45 < sepal length (cm) <= 5.55",
      "5.55 < sepal length (cm) <= 5.85", "5.85 < sepal length (cm) <= 6.15", "6.15 < sepal length (cm) <= 7.05",
      "sepal length (cm) > 7.05",
    ],
    [
      "sepal width (cm) <= 2.45", "2.45 < sepal width (cm) <= 2.95", "2.95 < sepal width (cm) <= 3.05",
      "3.05 < sepal width (cm) <= 3.35", "3.35 < sepal width (cm) <= 3.45", "3.45 < sepal width (cm) <= 3.55",
      "sepal width (cm) > 3.55",
    ],
    [
      "petal length (cm) <= 2.45", "2.45 < petal length (cm) <= 4.45", "4.45 < petal length (cm) <= 4.75",
      "4.75 < petal length (cm) <= 5.15", "petal length (cm) > 5.15",
    ],
    [
      "petal width (cm) <= 0.80", "0.80 < petal width (cm) <= 1.35", "1.35 < petal width (cm) <= 1.75",
      "1.75 < petal width (cm) <= 1.85", "petal width (cm) > 1.85",
    ],
  ]
  for i in 0..<4 {
    assert_eq(bins[i], expected[i])
  }
}

///|
// Stratified holdout. Neither the classifier nor LIME sees test rows during training.
test "Iris nearest centroid classifier on held-out rows and multiclass LIME" {
  let (x, y) = iris_fixture()
  let (train, predict) = train_iris(x, y)
  let model = @tabular.LimeTabularExplainer::new(
    train,
    class_names=["setosa", "versicolor", "virginica"],
    seed=43UL,
  )
  let mut correct = 0
  for i in 0..<150 {
    if i % 5 == 0 {
      let probs = predict([x[i]])[0]
      if probs[y[i]] >= probs[0] &&
        probs[y[i]] >= probs[1] &&
        probs[y[i]] >= probs[2] {
        correct += 1
      }
      if i % 50 == 0 {
        let exp = model.explain_instance(
          x[i],
          rows => predict(rows),
          labels=[0, 1, 2],
          num_samples=1200,
          num_features=4,
        )
        assert_eq(exp.predictions, probs)
        assert_eq(exp.explanations.length(), 3)
        for e in exp.explanations {
          assert_eq(e.features.length(), 4)
          assert_true(e.local_score.is_finite())
        }
        if i == 0 {
          assert_true(exp.explanations[0].features[0].index >= 2)
        }
      }
    }
  }
  assert_true(correct >= 26)
}
