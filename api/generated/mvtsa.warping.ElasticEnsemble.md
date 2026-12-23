> 1-NN ensemble of elastic distances (after Lines and Bagnall, 2015). Each member measure votes for the label of its nearest neighbour with a weight equal to its LOO accuracy on the training collection.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.ElasticEnsemble.html

# mvtsa.warping.ElasticEnsemble

classmvtsa.warping.ElasticEnsemble(*metrics=('euclidean','dtw','ddtw','wdtw','lcss','erp','msm','twed')*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/learning.html#ElasticEnsemble)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

1-NN ensemble of elastic distances (after Lines and Bagnall, 2015).

Each member measure votes for the label of its nearest neighbour with a weight equal to its LOO accuracy on the training collection.

Parameters:

**metrics**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``names``or` (`name`, `kwargs`) `pairs`

## Examples using `mvtsa.warping.ElasticEnsemble`

!

[Diagnosing and tuning warping](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/05_warping/plot_04_diagnostics_learning.html)

Diagnosing and tuning warping
