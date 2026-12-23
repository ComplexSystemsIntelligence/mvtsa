> Datasets: synthetic generators with known structure, process simulators, bundled real collections and loaders of public archives. Generators, process simulators, bundled UEA & UCR collections and fetchers.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/datasets.html

# Data sets

Datasets: synthetic generators with known structure, process simulators, bundled real collections and loaders of public archives.

Generators, process simulators, bundled UEA & UCR collections and fetchers.

## Functions

| [`make_piecewise_stationary`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_piecewise_stationary.html#mvtsa.datasets.make_piecewise_stationary)([n_segments, ...]) | Piecewise stationary Gaussian series. |
|---|---|
| [`make_correlation_switching`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_correlation_switching.html#mvtsa.datasets.make_correlation_switching)([n_segments, ...]) | Segments with equal means and variances but different correlation structure: in every state the variables are driven by `n_latent` hidden factors through a different (random orthonormal) loading matrix, whose principal subspaces are at least `min_angle_deg` apart. |
| [`make_dynamic_switching`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_dynamic_switching.html#mvtsa.datasets.make_dynamic_switching)([order, n_segments, ...]) | Linear time-variant SISO systems of Bankó (2015, Ch. |
| [`make_regime_process`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_regime_process.html#mvtsa.datasets.make_regime_process)([n_regimes, n_segments, ...]) | Recurring operating regimes of a process: every regime has its own operating point and latent correlation structure; the regimes recur in random order with smooth transitions. |
| [`make_energy_process`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_energy_process.html#mvtsa.datasets.make_energy_process)([n_segments, length, ...]) | Energy monitoring data in the spirit of Abonyi et al. (2013): the specific energy consumption (column 0, the key energy indicator) depends linearly on the load and the feed temperature (columns 1--2) with coefficients that change between operating ranges; the load itself varies smoothly. |
| [`simulate_ph_cstr`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.simulate_ph_cstr.html#mvtsa.datasets.simulate_ph_cstr)([base_flow, T, dt, ...]) | pH neutralization of a strong acid by a strong base in a continuous stirred tank (the pH case study of Bankó, 2015, Ch. |
| [`simulate_mma_cstr`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.simulate_mma_cstr.html#mvtsa.datasets.simulate_mma_cstr)(initiator_flow[, t_end, ...]) | Isothermal MMA polymerization CSTR (four states, one input). |
| [`make_cbf`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_cbf.html#mvtsa.datasets.make_cbf)([n_per_class, length, random_state]) | Cylinder--Bell--Funnel data (Saito, 1994): three classes of univariate patterns with random onset, duration and amplitude. |
| [`make_synthetic_control`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_synthetic_control.html#mvtsa.datasets.make_synthetic_control)([n_per_class, ...]) | Synthetic control chart patterns (Alcock and Manolopoulos, 1999): normal, cyclic, increasing trend, decreasing trend, upward shift, downward shift. |
| [`make_signatures`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_signatures.html#mvtsa.datasets.make_signatures)([n_writers, n_per_writer, ...]) | Synthetic on-line signatures: pen trajectories with five channels `[x,y,pressure,azimuth,altitude]`. |
| [`make_motion_collection`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_motion_collection.html#mvtsa.datasets.make_motion_collection)([n_per_class, ...]) | Multivariate motion-like series (accelerometer + gyroscope): every class is an activity with its own frequency content and inter-channel phase pattern, with random phase, amplitude and time warping. |
| [`make_correlation_sequences`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_correlation_sequences.html#mvtsa.datasets.make_correlation_sequences)([n_classes, ...]) | Collection whose classes differ only in the *sequence of correlation structures*. |
| [`make_dynamic_sequences`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_dynamic_sequences.html#mvtsa.datasets.make_dynamic_sequences)([n_classes, ...]) | Collection of input--output series `[u,y]` of a first-order system whose time constant follows a class-specific sequence of three values (fast, medium, slow). |
| [`random_time_warp`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.random_time_warp.html#mvtsa.datasets.random_time_warp)(x[, strength, n_knots, ...]) | Apply a smooth, monotone random time warping to a series (and resample it to `length`). |
| [`load_basic_motions`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.load_basic_motions.html#mvtsa.datasets.load_basic_motions)([split]) | BasicMotions: 6-channel activity recordings (see module doc). |
| [`load_japanese_vowels`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.load_japanese_vowels.html#mvtsa.datasets.load_japanese_vowels)([split]) | JapaneseVowels: 12-channel, variable-length speech data. |
| [`load_gunpoint`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.load_gunpoint.html#mvtsa.datasets.load_gunpoint)([split]) | GunPoint: univariate hand trajectories. |
| [`load_bundled`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.load_bundled.html#mvtsa.datasets.load_bundled)(name[, split]) | Load a bundled collection: `(list_of_series,labels)`. |
| [`data_home`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.data_home.html#mvtsa.datasets.data_home)() |  |
| [`fetch_ucr_uea`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.fetch_ucr_uea.html#mvtsa.datasets.fetch_ucr_uea)(name[, split]) | Download (once) and load a UCR/UEA archive data set. |
| [`fetch_tssb`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.fetch_tssb.html#mvtsa.datasets.fetch_tssb)([names]) | Download (once) and load TSSB series. |
| [`read_ts_file`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.read_ts_file.html#mvtsa.datasets.read_ts_file)(path) | Read a `.ts` file of the archives: `(list_of_series,labels)`. |

## Constants

| [`MMA_PARAMETERS`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.MMA_PARAMETERS.html#mvtsa.datasets.MMA_PARAMETERS) |  |
|---|---|
