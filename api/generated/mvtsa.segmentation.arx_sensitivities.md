> Sensitivities of the one-step-ahead prediction of an ARX model, hat y(k)=Σ_i a_i y(k-i)+Σ_j b_j u(k-d-j+1), with respect to its parameters: the regressor vector itself. Rows before the first full regressor are zero.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.arx_sensitivities.html

# mvtsa.segmentation.arx_sensitivities

mvtsa.segmentation.arx_sensitivities(*u*, *y*, *na=1*, *nb=1*, *delay=1*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/fisher.html#arx_sensitivities)

Sensitivities of the one-step-ahead prediction of an ARX model, $\hat y(k)=\sum_i a_i y(k-i)+\sum_j b_j u(k-d-j+1)$, with respect to its parameters: the regressor vector itself. Rows before the first full regressor are zero. Returns `(T,na+nb)`.
