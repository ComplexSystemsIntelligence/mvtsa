> Linear time-variant SISO systems of Bankó (2015, Ch. 4). A first-order system y(k+1)=a,y(k)+b,u(k) or a second-order system y(k+1)=a_1y(k)+a_2y(k-1)+b,u(k) is driven by a random step input;

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_dynamic_switching.html

# mvtsa.datasets.make_dynamic_switching

mvtsa.datasets.make_dynamic_switching(*order=1*, *n_segments=3*, *length=300*, *noise=0.01*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/datasets/generators.html#make_dynamic_switching)

Linear time-variant SISO systems of Bankó (2015, Ch. 4).

A first-order system $y(k+1)=a\,y(k)+b\,u(k)$ or a second-order system $y(k+1)=a_1y(k)+a_2y(k-1)+b\,u(k)$ is driven by a random step input; the parameters switch at the change points while the static gain is kept, so the segments differ only in their *dynamics*. Columns: `[u,y]`.

## Examples using `mvtsa.datasets.make_dynamic_switching`

!

[Dynamic PCA segmentation](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_02_dynamic_pca.html)

Dynamic PCA segmentation
