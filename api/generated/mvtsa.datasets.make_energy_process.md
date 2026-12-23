> Energy monitoring data in the spirit of Abonyi et al. (2013): the specific energy consumption (column 0, the key energy indicator) depends linearly on the load and the feed temperature (columns 1–2) with coefficients that change…

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_energy_process.html

# mvtsa.datasets.make_energy_process

mvtsa.datasets.make_energy_process(*n_segments=4*, *length=250*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/datasets/generators.html#make_energy_process)

Energy monitoring data in the spirit of Abonyi et al. (2013): the specific energy consumption (column 0, the key energy indicator) depends linearly on the load and the feed temperature (columns 1–2) with coefficients that change between operating ranges; the load itself varies smoothly. Returns `(X,change_points,states)`.

## Examples using `mvtsa.datasets.make_energy_process`

!

[Operating ranges of an energy indicator](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_06_energy_regression.html)

Operating ranges of an energy indicator
