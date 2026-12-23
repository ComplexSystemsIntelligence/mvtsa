> Band width maximizing the LOO 1-NN accuracy (ties: the narrowest). Returns (best_window, {window: accuracy}); None means no band. Diagnosing and tuning warping

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.learn_window.html

# mvtsa.warping.learn_window

mvtsa.warping.learn_window(*collection*, *labels*, *candidates=(0.0,0.02,0.05,0.1,0.2,None)*, *metric='dtw'*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/learning.html#learn_window)

Band width maximizing the LOO 1-NN accuracy (ties: the narrowest).

Returns `(best_window,{window:accuracy})`; `None` means no band.

## Examples using `mvtsa.warping.learn_window`

!

[Diagnosing and tuning warping](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/05_warping/plot_04_diagnostics_learning.html)

Diagnosing and tuning warping
