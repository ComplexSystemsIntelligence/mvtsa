> OED criteria of a Fisher information matrix. Returns logD (log-determinant; larger = more informative), E (condition number λ_max/λ_min, the modified E-criterion of Bernaerts et al. (2002) used by Dobos et al.;

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.oed_criteria.html

# mvtsa.segmentation.oed_criteria

mvtsa.segmentation.oed_criteria(*F*, *ridge=1e-12*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/fisher.html#oed_criteria)

OED criteria of a Fisher information matrix.

Returns `logD` (log-determinant; larger = more informative), `E` (condition number $\lambda_{max}/\lambda_{min}$, the modified E-criterion of Bernaerts et al. (2002) used by Dobos et al.; smaller = better), `Emin` (smallest eigenvalue; larger = better) and `A` (trace of the inverse, the mean parameter variance; smaller = better).
