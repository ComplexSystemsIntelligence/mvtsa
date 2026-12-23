# C Method index and migration

> This appendix lists the methods of the book with their classes or functions in mvtsa and their origins, and explains how to move from the group’s earlier MATLAB implementations to the package.

Source: https://complexsystemsintelligence.github.io/mvtsa/book/c-method-index-and-migration.html

## Appendix C
Method index and migration

This appendix lists the methods of the book with their classes or functions in mvtsa and their origins, and explains how to move from the group’s earlier MATLAB implementations to the package. Group marks methods developed at the University of Pannonia, new methods introduced in this book; the others implement methods of the literature. 

|  |
|---|
| Method | API | Origin |
|  |
|  |
|  |  |  |
| Segmentation |
|  |  |  |
| PCAsegmentation,T2andQcosts(group) | PCASegmenter,CostPCA | [[1],[2],[8]] |
| ModifiedGath–Gevafuzzysegmentation(group) | GGSegmenter | [[2]] |
| Kalmanfilteringandsegmentation(group) | kalman_smoother+anysegmenter | [[3]] |
| Dynamic-PCAsegmentation(group) | DPCASegmenter,select_dpca_lag | [[6],[46]] |
| Recursive-PCAon-linesegmentation(group) | RecursivePCASegmenter,RecursivePCA | [[13],[81],[82]] |
| Fisher-informationsegmentation(group) | FisherSegmenter | [[11],[12],[14],[88]] |
| Model-basedenergysegmentation(group) | CostRegression | [[16]] |
| Krzanowskineighbourmerging | KrzanowskiSegmenter | [[14],[21]] |
| CostsL2,L1,Gaussian,linear,AR,kernel | get_cost,COSTS | [[36],[72],[73]] |
| Bottom-up,top-down,slidingwindow,SWAB | BottomUp,TopDown,SlidingWindow,SWAB | [[76],[77],[78]] |
| Optimalpartitioning,PELT,penaltypath | OptimalPartition,PELT,penalty_path | [[24],[74],[75]] |
| Mergetree,segmentogram,persistence(new) | MergeTree,plot_segmentogram | thisbook |
| Relativereductionrate,permutationtest | select_n_segments | [[8],[79]] |
| Bayesianon-linechangepointdetection | BOCPD | [[25]] |
| StickyGaussianHMM | GaussianHMMSegmenter | [[91],[92]] |
| SparseGaussianstates | SparseGaussianStateSegmenter | [[95]] |
| Segment-then-clusterstates(new) | StateSegmenter | after[[93]] |
| ClaSP,FLUSS(centred) | ClaSPSegmenter,FLUSSSegmenter | [[27],[28]] |
| Predictivehomogeneity(new) | PredictiveSegmenter | after[[96]] |
| Consensussegmentation(new) | ConsensusSegmenter | thisbook |
| CUSUM,bufferedstreaming | CUSUMDetector,StreamSegmenter | [[97]] |
|  |  |  |
| Warping and similarity |
|  |  |  |
| Correlation-basedDTW,SEGPCA(group) | CBDTW,segpca_distance | [[4],[5]] |
| Dynamic-PCACBDTW(group) | CBDTW(lags=...) | [[8]] |
| MPLA,SPLA,MDPLA,tightnessofwarping(group) | PLADistance,tightness_of_warping | [[7]] |
| Episodealignment(group) | triangular_episodes,align_episodes | [[9],[10],[58]] |
| Riemannianandmixedsegmentdistances,episodeDTW(new) | LOCAL_DISTANCES,MixedSegmentDistance,episode_dtw | thisbook,with[[94],[122],[123]] |
| DTW,windows,steppatterns,lowerbounds | dtw,window_mask,lb_keogh,lb_kim | [[40],[41],[102],[103]] |
| DDTW,WDTW,ADTW,shapeDTW,FastDTW | ddtw,wdtw,adtw,shape_dtw,fast_dtw | [[104],[105],[106],[107],[108]] |
| DependentandindependentmultivariateDTW | dtw,dtw_independent | [[109],[110]] |
| LCSS,EDR,ERP,TWED,MSM | lcss,edr,erp,twed,msm | [[111],[112],[113],[114],[115]] |
| Soft-DTW,divergence,GAK,SBD | soft_dtw,soft_dtw_divergence,gak,sbd | [[29],[30],[117],[119]] |
| DBA,soft-DTWbarycenter,elasticensemble | dba,soft_dtw_barycenter,ElasticEnsemble | [[29],[33],[120]] |
|  |  |  |
| Clustering, representation, visualization |
|  |  |  |
| FuzzySammonmapping(group) | fuzzy_sammon | [[18]] |
| Neighbourhood-preservationtrajectoryclustering(group) | TrajectoryClustering | [[19]] |
| Six-sigmavisibilitygraphs(group) | six_sigma_visibility_graph | [[20]] |
| Decision-treedescriptionofregimes(group) | explain_states | [[17]] |
| k-Shape,DBAk-means,k-medoids,fuzzyc-medoids | KShape,TimeSeriesKMeans,KMedoids,FuzzyCMedoids | [[30],[33],[130],[131]] |
| Spectral,density-based,consensusclustering | SpectralClustering,DensityClustering,ConsensusClustering | [[133],[134],[135],[136]] |
| PAA,APCA,PLA,PIP,SAX,ABBA,SFA | paa,apca,pla,pip,sax,abba,sfa | [[49],[50],[51],[52],[55],[56],[57]] |
| Features,pathsignatures | extract_features,signature_features | after[[60],[62],[63]] |
| Visibility,recurrence,ordinalnetworks;images | visibility_graph,recurrence_network,ordinal_partition_network,gramian_angular_field | [[64],[65],[66],[68],[70]] |
| Matrixprofile,k-NNprofile | matrix_profile,knn_profile | [[26],[71]] |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### Migration from the MATLAB toolboxes



Two MATLAB implementations of the group’s methods are available on the MathWorks File Exchange: Correlation based dynamic time warping ofmultivariate time series (CBDTW) and Fuzzy clustering based time-seriessegmentation (the modified Gath–Geva algorithm). Table [C.2] maps their main steps to the package. Three differences matter in practice. First, mvtsa standardizes explicitly and records the statistics in the fitted object, so that queries are segmented “according to the database”. Second, change points are the first samples of new segments (0-based), and the boundaries 0 and T are not listed. Third, the number of principal components can be a fraction of explained variance, resolved once on the whole series and then kept fixed for every segment, which keeps segment models comparable.

Table C.2. From the MATLAB toolboxes to mvtsa.

| MATLABstep | mvtsa |
|---|---|
| bottom-upPCAsegmentationofaseries(T2orQcost) | PCASegmenter(n_segments,n_components,statistic="Q")orBottomUp("pca",...) |
| segmentPCAmodelsandthe1−sPCAcostmatrix | segment_models,segment_local_cost |
| DTWofthesegmentsequences(CBDTW) | CBDTW(...).fit(collection).pairwise() |
| SEGPCAbaseline | CBDTW(...,warping=False),segpca_distance |
| precision–recallevaluationofretrieval | precision_recall_curve_knn,plot_precision_recall |
| modifiedGath–Gevafuzzysegmentationwithcompatiblemerging | GGSegmenter(n_segments,n_components,merge=True) |
| fuzzymembershipsandsegmentmodels | memberships_,models_,centers_t_,sigmas_t_ |
|  |
