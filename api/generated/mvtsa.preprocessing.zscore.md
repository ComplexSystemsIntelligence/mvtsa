> Z-normalize every variable (zero mean, unit standard deviation). Constant variables become zero instead of NaN.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.zscore.html

# mvtsa.preprocessing.zscore

mvtsa.preprocessing.zscore(*X*, *axis=0*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/preprocessing.html#zscore)

Z-normalize every variable (zero mean, unit standard deviation).

Constant variables become zero instead of NaN.

```
>>> zscore([1.0, 2.0, 3.0]).ravel().round(3).tolist()
[-1.225, 0.0, 1.225]

```
