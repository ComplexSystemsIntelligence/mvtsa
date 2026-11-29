# Bundled data

| File | Content | Source |
|---|---|---|
| `basicmotions.npz` | BasicMotions: 80 smartwatch recordings (accelerometer + gyroscope, 6 channels, 100 samples) of four activities | UEA multivariate archive (Bagnall et al., 2018); data by J. Clements |
| `japanesevowels.npz` | JapaneseVowels: 640 utterances of /ae/ by 9 speakers, 12 LPC cepstrum coefficients, 7–29 samples | UEA archive; UCI repository; Kudo, Toyama & Shimbo (1999) |
| `gunpoint.npz` | GunPoint: 200 univariate hand trajectories, 150 samples | UCR archive (Dau et al., 2019); Ratanamahatana & Keogh (2005) |

The files were converted from the `.ts` distributions that the aeon toolkit
(BSD 3-clause license) redistributes. Every file stores the concatenated
values (`values`, float32), the series lengths (`lengths`), the class labels
(`labels`) and the archive split (`split`). Load them with
`mvtsa.datasets.load_basic_motions()`, `load_japanese_vowels()` and
`load_gunpoint()`.

References: A. Bagnall et al., The UEA multivariate time series
classification archive, 2018, arXiv:1811.00075. H. A. Dau et al., The UCR
time series archive, IEEE/CAA J. Autom. Sinica 6 (2019) 1293–1305.
M. Kudo, J. Toyama, M. Shimbo, Multidimensional curve classification using
passing-through regions, Pattern Recognition Letters 20 (1999) 1103–1111.
C. A. Ratanamahatana, E. Keogh, Three myths about dynamic time warping data
mining, SDM 2005.
