> Classification score profile of one series (or of X restricted to a range): entry i scores the split before subsequence i. Neighbours of the kNN classifier (odd).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.clasp_profile.html

# mvtsa.segmentation.clasp_profile

mvtsa.segmentation.clasp_profile(*X*, *width*, *k=3*, *exclusion=None*, *score='macro_f1'*, *knn=None*, *normalize=True*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/profiles.html#clasp_profile)

Classification score profile of one series (or of `X` restricted to a range): entry `i` scores the split before subsequence `i`.

Parameters:

**width**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Subsequence width.

**k**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Neighbours of the kNN classifier (odd).

**exclusion**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Splits closer than `exclusion` subsequences to the ends get score 0 (default `5*width`, at most a quarter of the profile).

**score**{“macro_f1”, “accuracy”}
