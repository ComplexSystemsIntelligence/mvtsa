> Probabilistic PCA (Tipping and Bishop, 1999). The data are modelled as x = W y + μ + ε with ysim N(0,I_q) and εsim N(0,σ^2 I), so xsim N(μ, C) with C = WW^mathsf T+σ^2 I.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.PPCAModel.html

# mvtsa.representation.PPCAModel

classmvtsa.representation.PPCAModel(*n_components=1*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/pca_models.html#PPCAModel)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Probabilistic PCA (Tipping and Bishop, 1999).

The data are modelled as $x = W y + \mu + \varepsilon$ with $y\sim N(0,I_q)$ and $\varepsilon\sim N(0,\sigma^2 I)$, so $x\sim N(\mu, C)$ with $C = WW^{\mathsf T}+\sigma^2 I$. The maximum likelihood solution uses the leading eigenvectors of the (weighted) sample covariance and the mean of the discarded eigenvalues.

logpdf(*X*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/pca_models.html#PPCAModel.logpdf)

Log-density of every row of `X` under the fitted model.
