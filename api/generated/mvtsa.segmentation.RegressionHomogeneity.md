> Dissimilarity of two segments by cross-prediction. Any scikit-learn regressor (default: ordinary least squares). Predict every variable from the others, or targets from inputs.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.RegressionHomogeneity.html

# mvtsa.segmentation.RegressionHomogeneity

classmvtsa.segmentation.RegressionHomogeneity(*estimator=None*, *mode='all_from_others'*, *targets=None*, *inputs=None*, *cv=3*, *max_samples=300*, *random_state=0*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/predictive.html#RegressionHomogeneity)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Dissimilarity of two segments by cross-prediction.

Parameters:

**estimator**`regressor`, `optional`

Any scikit-learn regressor (default: ordinary least squares).

**mode**{“all_from_others”, “targeted”}

Predict every variable from the others, or `targets` from `inputs`.

**targets, inputs**`sequences``of``column``indices` (`mode="targeted"`)

**cv**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Folds of the within-segment cross-validation.

**The dissimilarity is :math:`maxbigl(0,log(e_{cross}/e_{within})bigr)`**

**with mean squared errors averaged over both directions and all targets.**
