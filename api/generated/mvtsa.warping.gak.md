> Global alignment kernel with a Gaussian local kernel. sigma defaults to the bandwidth heuristic of Cuturi (2011), σ=median distancesqrtmedian length; triangular > 0 restricts the alignments to a band (triangular kernel weights).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.gak.html

# mvtsa.warping.gak

mvtsa.warping.gak(*x*, *y*, *sigma=None*, *triangular=0*, *normalize=True*, *log=False*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/elastic.html#gak)

Global alignment kernel with a Gaussian local kernel.

`sigma` defaults to the bandwidth heuristic of Cuturi (2011), $\sigma=\text{median distance}\sqrt{\text{median length}}$; `triangular>0` restricts the alignments to a band (triangular kernel weights). With `normalize` the kernel is divided by the geometric mean of the self-similarities (values in (0, 1]).
