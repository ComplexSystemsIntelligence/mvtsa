> LCSS distance 1-LCSS/min(T_x,T_y). Two samples match if every coordinate differs by at most epsilon (default: a quarter of the mean standard deviation) and their indices by at most delta (an int, a fraction of the length, or…

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.lcss.html

# mvtsa.warping.lcss

mvtsa.warping.lcss(*x*, *y*, *epsilon=None*, *delta=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/elastic.html#lcss)

LCSS distance $1-LCSS/\min(T_x,T_y)$.

Two samples match if every coordinate differs by at most `epsilon` (default: a quarter of the mean standard deviation) and their indices by at most `delta` (an int, a fraction of the length, or `None`).
