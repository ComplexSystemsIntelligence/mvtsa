> shapeDTW: DTW on local shape descriptors of every sample; the optimal path is used to accumulate the raw sample distances (Zhao and Itti, 2018). Descriptors: "raw", "derivative", "slope", "paa".

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.shape_dtw.html

# mvtsa.warping.shape_dtw

mvtsa.warping.shape_dtw(*x*, *y*, *width=9*, *descriptor='slope'*, *window=None*, *return_path=False*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/dtw.html#shape_dtw)

shapeDTW: DTW on local shape descriptors of every sample; the optimal path is used to accumulate the *raw* sample distances (Zhao and Itti, 2018). Descriptors: `"raw"`, `"derivative"`, `"slope"`, `"paa"`.
