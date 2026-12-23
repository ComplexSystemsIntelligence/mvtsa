> Remove change points whose removal increases the total cost by less than min_gain (default: relative times the cost of the unsegmented series), weakest first.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.simplify.prune_change_points.html

# mvtsa.simplify.prune_change_points

mvtsa.simplify.prune_change_points(*segmentation*, *X*, *cost='l2'*, *min_gain=None*, *relative=0.01*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/simplify.html#prune_change_points)

Remove change points whose removal increases the total cost by less than `min_gain` (default: `relative` times the cost of the unsegmented series), weakest first.
