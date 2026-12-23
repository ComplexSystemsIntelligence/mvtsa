> Common interface of all segmentation methods. Subclasses implement _segment(X) -> Segmentation. fit stores the result in segmentation_ and change_points_; segment returns it.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html

# mvtsa.segmentation.BaseSegmenter

classmvtsa.segmentation.BaseSegmenter[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/_base.html#BaseSegmenter)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Common interface of all segmentation methods.

Subclasses implement `_segment(X)->Segmentation`. `fit` stores the result in `segmentation_` and `change_points_`; `segment` returns it. Parameters follow the scikit-learn conventions (`get_params`, `set_params`, `sklearn.base.clone` work).

fit_predict(*X*, *y=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/_base.html#BaseSegmenter.fit_predict)

Per-sample labels: state labels if the method assigns states, otherwise segment indices.

segment(*X*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/_base.html#BaseSegmenter.segment)

Segment `X` and return the `Segmentation`.
