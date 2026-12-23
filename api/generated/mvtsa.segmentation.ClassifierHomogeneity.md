> Dissimilarity of two segments by a classifier two-sample test. Any scikit-learn classifier (default: 5-nearest neighbours). Folds of the stratified cross-validation.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.ClassifierHomogeneity.html

# mvtsa.segmentation.ClassifierHomogeneity

classmvtsa.segmentation.ClassifierHomogeneity(*estimator=None*, *cv=3*, *window=1*, *max_samples=200*, *random_state=0*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/predictive.html#ClassifierHomogeneity)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Dissimilarity of two segments by a classifier two-sample test.

Parameters:

**estimator**`classifier`, `optional`

Any scikit-learn classifier (default: 5-nearest neighbours).

**cv**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Folds of the stratified cross-validation.

**window**[`int`](https://docs.python.org/3/builtins/functions.html#int)

If larger than 1, short stacked windows are classified instead of single samples (captures dynamics).

**max_samples**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Samples drawn from each segment.
