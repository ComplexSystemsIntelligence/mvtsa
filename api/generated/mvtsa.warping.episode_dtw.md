> DTW over episode sequences (an mvtsa extension). Local cost of episodes a, b: w_p(1-S_ab/10)+w_d,lvertlog(L_a/L_b)rvert+w_m, lvert m_a-m_brvert/(lvert m_arvert+lvert m_brvert).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.episode_dtw.html

# mvtsa.warping.episode_dtw

mvtsa.warping.episode_dtw(*e1*, *e2*, *w_primitive=1.0*, *w_duration=0.5*, *w_magnitude=0.5*, *return_path=False*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/alignment.html#episode_dtw)

DTW over episode sequences (an mvtsa extension).

Local cost of episodes $a, b$: $w_p(1-S_{ab}/10)+w_d\,\lvert\log(L_a/L_b)\rvert+w_m\,
\lvert m_a-m_b\rvert/(\lvert m_a\rvert+\lvert m_b\rvert)$.

## Examples using `mvtsa.warping.episode_dtw`

!

[Comparing qualitative trends: episode alignment](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_07_episodes.html)

Comparing qualitative trends: episode alignment
