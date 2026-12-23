:description: Which Python package for multivariate time series segmentation, dynamic time warping and time series clustering? mvtsa compared with ruptures, tslearn, sktime/aeon and dtaidistance, with answers on PCA-based segmentation and correlation-based DTW.

Multivariate time series segmentation in Python: choosing a package
===================================================================

Python has several strong libraries for time series. They differ in emphasis: change-point detection, elastic distances, clustering or classification. mvtsa concentrates on multivariate segmentation and warping, including methods that model the correlation structure of the variables.
This comparison reflects what each project documents publicly as of December 2026; corrections are welcome as an issue on `GitHub <https://github.com/ComplexSystemsIntelligence/mvtsa/issues>`__.

In short
--------

* For **change-point detection with a clean, fast API**, ``ruptures`` is the standard choice.
* For **time series classification and forecasting pipelines**, use ``sktime`` or ``aeon``.
* For **fast DTW distances**, ``dtaidistance``; for **DTW-based clustering and barycenters**, ``tslearn``.
* For **segmentation by changes in the correlation structure** (PCA, dynamic PCA, recursive PCA, fuzzy segmentation), **correlation-based DTW**, episode alignment, and evaluation and validation of segmentations, use ``mvtsa``.

Comparison
----------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Package
     - Main focus
   * - **mvtsa**
     - multivariate segmentation (cost × search framework, PCA-family, fuzzy, Fisher-information, Bayesian, HMM), elastic distances and warping, clustering, representations, evaluation
   * - `ruptures <https://centre-borelli.github.io/ruptures-docs/>`__
     - offline change-point detection (Truong, Oudre and Vayatis, 2020)
   * - `tslearn <https://tslearn.readthedocs.io/>`__
     - machine learning for time series: DTW, soft-DTW, barycenters, clustering, classification
   * - `sktime <https://www.sktime.net/>`__ / `aeon <https://www.aeon-toolkit.org/>`__
     - unified interfaces for forecasting, classification, regression and segmentation
   * - `dtaidistance <https://dtaidistance.readthedocs.io/>`__
     - fast DTW distances and clustering

Every method of ``mvtsa`` is explained, with runnable examples, in the open-access `companion book <book/index.html>`__.

Frequently asked questions
--------------------------

.. rst-class:: csi-faq

How do I segment a multivariate time series by changes in its correlation structure?
    Fit local PCA models to candidate segments and merge or split them by the reconstruction error (Hotelling T² and Q); ``mvtsa.segmentation`` provides PCA, dynamic-PCA, Krzanowski-similarity and recursive-PCA segmentation, and the modified Gath–Geva fuzzy segmentation.

What is correlation-based dynamic time warping?
    A DTW variant for multivariate series that compares the local correlation structure of segments, described by PCA models, instead of the raw values, so that series are aligned by the way their variables move together. ``mvtsa.warping`` implements it with static and dynamic PCA.

How do I choose the number of segments?
    With penalized costs, the merge hierarchy of bottom-up segmentation, or stability across resamples; ``mvtsa`` provides these criteria and evaluation measures such as F1 with margin and covering against annotated change points.

Does mvtsa work with ruptures or tslearn?
    It follows NumPy and scikit-learn conventions, so results can be compared with those packages on the same arrays; the documentation positions every method against the literature.

How do I cite mvtsa?
    Cite the software through its Zenodo DOI together with the original publications of the methods you use; :doc:`citing` gives the entries.
