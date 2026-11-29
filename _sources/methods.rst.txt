Method lineage
==============

Where the methods of ``mvtsa`` come from. *Group* marks the methods developed
by János Abonyi and his co-workers at the University of Pannonia (and its
predecessor, the University of Veszprém); *new* marks methods introduced in
this package; the other rows implement methods of the literature.

Segmentation
------------

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Method
     - API
     - Origin
   * - PCA segmentation with the T² and Q statistics (group)
     - ``PCASegmenter``, ``CostPCA``
     - Abonyi, Feil, Németh, Árva (2003, 2005); Bankó (2015)
   * - Modified Gath–Geva fuzzy segmentation (group)
     - ``GGSegmenter``
     - Abonyi, Feil, Németh, Árva, *Fuzzy Sets and Systems* 149 (2005)
   * - Kalman-filtered segmentation of process transitions (group)
     - ``preprocessing.kalman_smoother`` + any segmenter
     - Feil, Abonyi, Németh, Árva, *Comput. Chem. Eng.* 29 (2005)
   * - Dynamic-PCA segmentation (group)
     - ``DPCASegmenter``, ``select_dpca_lag``
     - Bankó, Dobos, Abonyi (2011); Ku, Storer, Georgakis (1995)
   * - Recursive-PCA on-line segmentation (group)
     - ``RecursivePCASegmenter``
     - Dobos, Abonyi, *Chem. Eng. Sci.* 75 (2012)
   * - Fisher-information segmentation for experiment design (group)
     - ``FisherSegmenter``
     - Dobos, Bankó, Abonyi (2009, 2010); Dobos, Abonyi, *Chem. Eng. Sci.* 101 (2013)
   * - Model-based segmentation of energy indicators (group)
     - ``CostRegression``
     - Abonyi, Kulcsár, Balaton, Nagy, *Chem. Eng. Trans.* 35 (2013)
   * - Bottom-up, top-down, sliding window, SWAB
     - ``BottomUp``, ``TopDown``, ``SlidingWindow``, ``SWAB``
     - Keogh, Chu, Hart, Pazzani (2001); Scott, Knott (1974)
   * - Optimal partitioning, PELT, penalty path
     - ``OptimalPartition``, ``PELT``, ``penalty_path``
     - Auger, Lawrence (1989); Killick, Fearnhead, Eckley (2012); Haynes et al. (2017)
   * - Number of segments by permutation tests
     - ``permutation_test_segments``
     - Vasko, Toivonen (2002)
   * - Merge hierarchy, segmentogram, merge persistence (new)
     - ``MergeTree``, ``plot_segmentogram``
     - this package
   * - Bayesian on-line change point detection
     - ``BOCPD``
     - Adams, MacKay (2007)
   * - Sticky Gaussian HMM
     - ``GaussianHMMSegmenter``
     - Rabiner (1989); Fox et al. (2011)
   * - Sparse Gaussian state segmentation
     - ``SparseGaussianStateSegmenter``
     - after Hallac et al. (2017)
   * - ClaSP, FLUSS
     - ``ClaSPSegmenter``, ``FLUSSSegmenter``
     - Ermshaus, Schäfer, Leser (2023); Gharghabi et al. (2017)
   * - Segment-then-cluster states with Wasserstein distances (new)
     - ``StateSegmenter``
     - this package
   * - Predictive homogeneity with any scikit-learn model (new)
     - ``PredictiveSegmenter``
     - this package, after the classifier two-sample test (Lopez-Paz, Oquab, 2017)
   * - Consensus segmentation by boundary agreement (new)
     - ``ConsensusSegmenter``
     - this package

Warping and similarity
----------------------

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Method
     - API
     - Origin
   * - Correlation-based DTW and SEGPCA (group)
     - ``CBDTW``, ``segpca_distance``
     - Bankó, Abonyi, *Expert Syst. Appl.* 39 (2012)
   * - Process-dynamics-aware (dynamic-PCA) CBDTW (group)
     - ``CBDTW(lags=...)``
     - Bankó (2015), thesis II
   * - MPLA, SPLA, MDPLA and the tightness of warping (group)
     - ``PLADistance``, ``tightness_of_warping``
     - Bankó, Abonyi, *Expert Syst. Appl.* 42 (2015)
   * - Episode representation and sequence alignment (group)
     - ``triangular_episodes``, ``align_episodes``
     - Balaskó, Bankó, Abonyi (2007); Balaskó, Németh, Abonyi (2007); Cheung, Stephanopoulos (1990)
   * - Riemannian and mixed segment distances, episode DTW (new)
     - ``LOCAL_DISTANCES``, ``MixedSegmentDistance``, ``episode_dtw``
     - this package
   * - DTW, constraints, lower bounds
     - ``dtw``, ``window_mask``, ``lb_keogh``
     - Sakoe, Chiba (1978); Itakura (1975); Keogh, Ratanamahatana (2005)
   * - DDTW, WDTW, ADTW, shapeDTW, FastDTW, DTW_I
     - ``ddtw``, ``wdtw``, ``adtw``, ``shape_dtw``, ``fast_dtw``, ``dtw_independent``
     - Keogh, Pazzani (2001); Jeong et al. (2011); Herrmann, Webb (2023); Zhao, Itti (2018); Salvador, Chan (2007); Shokoohi-Yekta et al. (2017)
   * - LCSS, EDR, ERP, TWED, MSM
     - ``lcss``, ``edr``, ``erp``, ``twed``, ``msm``
     - Vlachos et al. (2002); Chen et al. (2005); Chen, Ng (2004); Marteau (2009); Stefan et al. (2013)
   * - Soft-DTW, divergence, GAK, SBD
     - ``soft_dtw``, ``soft_dtw_divergence``, ``gak``, ``sbd``
     - Cuturi, Blondel (2017); Blondel, Mensch, Vert (2021); Cuturi (2011); Paparrizos, Gravano (2015)
   * - DBA, soft-DTW barycenter, elastic ensemble
     - ``dba``, ``soft_dtw_barycenter``, ``ElasticEnsemble``
     - Petitjean et al. (2011); Cuturi, Blondel (2017); Lines, Bagnall (2015)

Clustering, representation and visualization
--------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Method
     - API
     - Origin
   * - Fuzzy Sammon mapping (group)
     - ``viz.fuzzy_sammon``
     - Feil, Balaskó, Abonyi, *Soft Computing* 11 (2007)
   * - Neighbourhood-preservation trajectory clustering (group)
     - ``TrajectoryClustering``
     - Tarcsay, Abonyi, Németh, *Digital Chem. Eng.* (2025)
   * - Six-sigma (zone-labelled) visibility graphs (group)
     - ``six_sigma_visibility_graph``
     - Ferenczi, Kummer, Abonyi, *Scientific Reports* 16 (2026)
   * - Decision-tree description of operating regimes (group)
     - ``explain.explain_states``
     - Varga, Szeifert, Réti, Abonyi (2007)
   * - k-Shape, DBA k-means, k-medoids, fuzzy c-medoids
     - ``KShape``, ``TimeSeriesKMeans``, ``KMedoids``, ``FuzzyCMedoids``
     - Paparrizos, Gravano (2015); Petitjean et al. (2011); Kaufman, Rousseeuw (1990); Krishnapuram et al. (2001)
   * - PAA, APCA, PLA, PIP, SAX, ABBA, SFA
     - ``representation.*``
     - Keogh et al. (2001); Yi, Faloutsos (2000); Chung et al. (2001); Lin et al. (2007); Elsworth, Güttel (2020); Schäfer, Högqvist (2012)
   * - Features and path signatures
     - ``extract_features``, ``signature_features``
     - after Lubba et al. (2019); Chen (1958); Lyons (2014)
   * - Visibility, recurrence and ordinal networks
     - ``visibility_graph``, ``recurrence_network``, ``ordinal_partition_network``
     - Lacasa et al. (2008); Luque et al. (2009); Marwan et al. (2009); Small (2013)

The full references are in the bibliography of the :doc:`book <book>`.
