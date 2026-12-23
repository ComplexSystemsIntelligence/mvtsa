> Preprocessing of multivariate time series. Normalization, resampling, missing values, smoothing and derivatives, lag (Hankel) embedding used by dynamic PCA, delay-coordinate embedding with lag and dimension selection, and a…

Source: https://complexsystemsintelligence.github.io/mvtsa/api/preprocessing.html

# Preprocessing

Preprocessing of multivariate time series.

Normalization, resampling, missing values, smoothing and derivatives, lag (Hankel) embedding used by dynamic PCA, delay-coordinate embedding with lag and dimension selection, and a linear Kalman filter / RTS smoother for model-based state estimation before segmentation (Feil et al., 2005).

Scaling, resampling, missing values, smoothing, derivatives, lag matrices, delay embedding and Kalman smoothing.

## Classes

| [`Standardizer`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.Standardizer.html#mvtsa.preprocessing.Standardizer)([method]) | Fit-once, apply-many standardization (for pipelines and deployment). |
|---|---|

## Functions

| [`zscore`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.zscore.html#mvtsa.preprocessing.zscore)(X[, axis]) | Z-normalize every variable (zero mean, unit standard deviation). |
|---|---|
| [`minmax`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.minmax.html#mvtsa.preprocessing.minmax)(X[, feature_range]) | Scale every variable to `feature_range`. |
| [`robust_scale`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.robust_scale.html#mvtsa.preprocessing.robust_scale)(X) | Center by the median and scale by the interquartile range. |
| [`resample`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.resample.html#mvtsa.preprocessing.resample)(X, length[, kind]) | Resample a series to `length` samples by interpolation over [0, 1]. |
| [`resample_collection`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.resample_collection.html#mvtsa.preprocessing.resample_collection)(data[, length, kind]) | Resample every series of a collection to a common length. |
| [`fill_missing`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.fill_missing.html#mvtsa.preprocessing.fill_missing)(X[, method]) | Fill NaN values column-wise by `"linear"` interpolation, `"ffill"` (last observation carried forward) or `"mean"`. |
| [`moving_average`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.moving_average.html#mvtsa.preprocessing.moving_average)(X, window) | Centered moving average (edges use the available samples). |
| [`smooth`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.smooth.html#mvtsa.preprocessing.smooth)(X[, method, window, order, sigma]) | Smooth every variable: `"savgol"` (Savitzky--Golay), `"gaussian"` or `"moving"` average. |
| [`derivative`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.derivative.html#mvtsa.preprocessing.derivative)(X[, order, method, window]) | First or second derivative per sample (`"gradient"` = central differences, `"savgol"` = Savitzky--Golay derivative filter). |
| [`keogh_derivative`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.keogh_derivative.html#mvtsa.preprocessing.keogh_derivative)(X) | Derivative estimate of Keogh and Pazzani (2001) used by derivative DTW: `d_t=((x_t-x_{t-1})+(x_{t+1}-x_{t-1})/2)/2`; the end values copy their neighbours. |
| [`dynamize`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.dynamize.html#mvtsa.preprocessing.dynamize)(X, lags) | Lag-extended data matrix of dynamic PCA (Ku, Storer and Georgakis, 1995). |
| [`delay_embedding`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.delay_embedding.html#mvtsa.preprocessing.delay_embedding)(x, dim[, tau]) | Delay-coordinate embedding of a univariate series (Takens): rows `[x(t),x(t+tau),...,x(t+(dim-1)tau)]`. |
| [`ami_lag`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.ami_lag.html#mvtsa.preprocessing.ami_lag)(x[, max_lag, bins]) | Embedding delay at the first minimum of the average mutual information (Fraser and Swinney, 1986). |
| [`false_nearest_neighbors`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.false_nearest_neighbors.html#mvtsa.preprocessing.false_nearest_neighbors)(x, tau[, max_dim, ...]) | Embedding dimension by the false nearest neighbour method of Kennel, Brown and Abarbanel (1992). |
| [`kalman_smoother`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.kalman_smoother.html#mvtsa.preprocessing.kalman_smoother)(Y, A, C, Q, R[, x0, P0, B, ...]) | Linear Kalman filter and Rauch--Tung--Striebel smoother. |
| [`detrend`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.detrend.html#mvtsa.preprocessing.detrend)(X[, order]) | Remove a polynomial trend of the given order from every variable. |
