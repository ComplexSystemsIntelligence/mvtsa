> Linear Kalman filter and Rauch–Tung–Striebel smoother. Model: x(k+1) = A x(k) + B u(k) + w, y(k) = C x(k) + v with w ~ N(0, Q), v ~ N(0, R). Returns the (smoothed) state estimates (T, n_x) and their covariances (T, n_x, n_x).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.kalman_smoother.html

# mvtsa.preprocessing.kalman_smoother

mvtsa.preprocessing.kalman_smoother(*Y*, *A*, *C*, *Q*, *R*, *x0=None*, *P0=None*, *B=None*, *U=None*, *smooth=True*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/preprocessing.html#kalman_smoother)

Linear Kalman filter and Rauch–Tung–Striebel smoother.

Model: `x(k+1)=Ax(k)+Bu(k)+w`, `y(k)=Cx(k)+v` with `w~N(0,Q)`, `v~N(0,R)`. Returns the (smoothed) state estimates `(T,n_x)` and their covariances `(T,n_x,n_x)`. State estimates of a first-principles model are a better basis for segmentation than raw, noisy measurements (Feil, Abonyi, Németh and Árva, 2005).
