> Decision-tree explanation of state labels. Explaining operating regimes

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.explain.explain_states.html

# mvtsa.explain.explain_states

mvtsa.explain.explain_states(*X*, *labels*, *names=None*, *max_depth=3*, *min_samples_leaf=10*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/explain.html#explain_states)

Decision-tree explanation of state labels.

Parameters:

**labels**per-sample `state``labels` (`or``a``Segmentation``with``state``labels`)

Returns:

[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)`with``tree` (`the``fitted``classifier`), `accuracy` (`training`

`accuracy`), `rules` (`text`) `and``importances` ([`pandas`](https://pandas.pydata.org/docs/index.html#module-pandas)`Series`).

## Examples using `mvtsa.explain.explain_states`

!

[Explaining operating regimes](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_03_regime_explanation.html)

Explaining operating regimes
