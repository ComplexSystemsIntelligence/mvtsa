# A API reference

> This appendix lists every public class and function of mvtsa, module by module, with the first sentence of its docstring.

Source: https://complexsystemsintelligence.github.io/mvtsa/book/a-api-reference.html

## Appendix A
API reference

This appendix lists every public class and function of mvtsa, module by module, with the first sentence of its docstring. The lists are generated from the __all__ attribute of each module by book/build_api_appendix.py, so they are complete by construction; the full signatures, parameters, and attributes are in the online documentation and in the docstrings (help(mvtsa.segmentation.PCASegmenter)). The conventions of the API are described in section [2.6](https://complexsystemsintelligence.github.io/mvtsa/book/02-foundations.html#x4-240002.6), the notation of the docstrings in table [2.1](https://complexsystemsintelligence.github.io/mvtsa/book/02-foundations.html#x4-16001r1).

### A.1 mvtsa: Core objects and shortcuts



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| Segmentation | class | Asegmentationofoneseries |
| as_series | function | ReturnXasa2-Dfloatarray(T,n) |
| as_collection | function | Returnacollectionofseriesasalistof(T_i,n)arrays |
| segment | function | One-linesegmentation:segment(X,"pca",n_segments=4) |
| pairwise_distances | function | Distancematrixofacollection(orbetweentwocollections) |
| segmentation | module | subpackage,seesectionmvtsa.segmentation |
| warping | module | subpackage,seesectionmvtsa.warping |
| clustering | module | subpackage,seesectionmvtsa.clustering |
| representation | module | subpackage,seesectionmvtsa.representation |
| evaluation | module | subpackage,seesectionmvtsa.evaluation |
| viz | module | subpackage,seesectionmvtsa.viz |
| mlops | module | subpackage,seesectionmvtsa.mlops |
| datasets | module | subpackage,seesectionmvtsa.datasets |
| preprocessing | module | subpackage,seesectionmvtsa.preprocessing |
| distances | module | subpackage,seesectionmvtsa.distances |
| simplify | module | subpackage,seesectionmvtsa.simplify |
| explain | module | subpackage,seesectionmvtsa.explain |
| io | module | subpackage,seesectionmvtsa.io |
| __version__ | constant | strconstant |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.2 mvtsa.preprocessing: Preprocessing



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| zscore | function | Z-normalizeeveryvariable(zeromean,unitstandarddeviation) |
| minmax | function | Scaleeveryvariabletofeature_range |
| robust_scale | function | Centerbythemedianandscalebytheinterquartilerange |
| Standardizer | class | Fit-once,apply-manystandardization(forpipelinesanddeployment) |
| resample | function | Resampleaseriestolengthsamplesbyinterpolationover[0,1] |
| resample_collection | function | Resampleeveryseriesofacollectiontoacommonlength |
| fill_missing | function | FillNaNvaluescolumn-wiseby"linear"interpolation,"ffill"(lastobservationcarriedforward)or"mean" |
| moving_average | function | Centeredmovingaverage(edgesusetheavailablesamples) |
| smooth | function | Smootheveryvariable:"savgol"(Savitzky–Golay),"gaussian"or"moving"average |
| derivative | function | Firstorsecondderivativepersample("gradient"=centraldifferences,"savgol"=Savitzky–Golayderivativefilter) |
| keogh_derivative | function | DerivativeestimateofKeoghandPazzani(2001)usedbyderivativeDTW:d_t=((x_t-x_{t-1})+(x_{t+1}-x_{t-1})/2)/2;theendvaluescopytheirneighbo |
| dynamize | function | Lag-extendeddatamatrixofdynamicPCA(Ku,StorerandGeorgakis,1995) |
| delay_embedding | function | Delay-coordinateembeddingofaunivariateseries(Takens):rows[x(t),x(t+tau),...,x(t+(dim-1)tau)] |
| ami_lag | function | Embeddingdelayatthefirstminimumoftheaveragemutualinformation(FraserandSwinney,1986) |
| false_nearest_neighbors | function | EmbeddingdimensionbythefalsenearestneighbourmethodofKennel,BrownandAbarbanel(1992) |
| kalman_smoother | function | LinearKalmanfilterandRauch–Tung–Striebelsmoother |
| detrend | function | Removeapolynomialtrendofthegivenorderfromeveryvariable |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.3 mvtsa.representation: Representations



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| PCAModel | class | Principalcomponentmodelwithmonitoringstatistics |
| PPCAModel | class | ProbabilisticPCA(TippingandBishop,1999) |
| RecursivePCA | class | Recursive(exponentiallyweighted)PCAwithavariableforgettingfactor |
| select_dpca_lag | function | NumberoflagsofdynamicPCA |
| resolve_n_components | function | Numberofretainedcomponents |
| krzanowski_similarity | function | Krzanowski’sPCAsimilarityfactor(1979):sPCA=1ptr(U1TU2U2TU1)=1p∑i,jcos⁡2Θij |
| lambda_similarity | function | Eigenvalue-weightedPCAsimilarityfactor(Johannesmeyer,1999;SinghalandSeborg,2002) |
| eros_similarity | function | Eros,theextendedFrobeniusnormsimilarityofYangandShahabi(2004):∑iwi\|cos⁡Θi\|overcorrespondingeigenvectors |
| eros_weights | function | Erosweights(YangandShahabi,2004):thenormalizedeigenvalueprofilesaveragedoveralearningset,renormalizedtosumtoone |
| principal_angles | function | Principalangles(radians,increasing)betweenthecolumnspacesofU1andU2(orthonormalizedinternally) |
| grassmann_distance | function | Geodesic(arc-length)distanceontheGrassmannmanifold:∑i𝜃i2 |
| chordal_distance | function | Projection(chordal)distance∑isin⁡2𝜃i |
| mean_distance_similarity | function | DistancesimilarityfactorofSinghalandSeborg(2005):theprobabilitythattheMahalanobisdistancebetweenthemeansisexceededunderastandardnormalref |
| log_euclidean_distance | function | ∥log⁡A−log⁡B∥F(Arsignyetal.,2007) |
| affine_invariant_distance | function | ∑ilog⁡2λi(A−1B)(Pennecetal.,2006) |
| bures_wasserstein_distance | function | (trA+trB−2tr(A1∕2BA1∕2)1∕2)1∕2,the2-WassersteindistanceoftwocenteredGaussi |
| gaussian_w2_distance | function | 2-WassersteindistancebetweenN(μ1,A)andN(μ2,B) |
| gaussian_jeffreys_divergence | function | SymmetricKullback–Leibler(Jeffreys)divergenceoftwoGaussians |
| spd_mean | function | MeanofSPDmatrices:"log_euclidean"(closedform)or"euclidean" |
| paa | function | PAAofeveryvariable:(n_segments,n)framemeans(framesofnearlyequallengthwhenTisnotdivisible) |
| inverse_paa | function | Step-functionreconstructionofaPAArepresentation |
| apca | function | APCA:bottom-upsegmentationwiththeL2cost(segmentmeansareSegmentation.to_frame(X)) |
| PLA | class | Piecewiselinearapproximationofa(multivariate)series |
| pla | function | Piecewiselinearapproximation |
| pip | function | Indicesofthekperceptuallyimportantpointsofaunivariateseries:startwiththeendpointsandrepeatedlyaddthepointfarthestfromthelinejoiningits |
| SAX | class | SAXtransformwithn_segmentsPAAframesandalphabet_sizesymbols |
| sax | function | ShorthandforSAX(n_segments,alphabet_size).transform(x) |
| abba | function | ABBAsymbolicrepresentationofaunivariateseries |
| sfa | function | SFAwordofaunivariateseries:thefirstn_coefficientsreal/imaginaryDFTvaluesdiscretizedbyper-coefficientbreakpoints(equi-depthbinslearnedfromthe |
| Episode | class | Oneepisode:primitivecode,half-opensamplerangeandmagnitude(signedchangeofthesignalovertheepisode) |
| triangular_episodes | function | Episodesequenceofaunivariatesignal |
| episode_string | function | Theprimitivecodesofanepisodesequenceasastring |
| size_classes | function | Sizeclass("small","medium","large")ofeveryepisodefromitsdurationandabsolutemagnitude |
| multivariate_episodes | function | Episodesofamultivariatesignal:ofthefirstprincipalcomponent(method="pca",asinBalaskóetal.,2007)orofeveryvariable("each",returnsalistofs |
| PRIMITIVES | constant | Lettersofthesevenqualitativeepisodeprimitives |
| DIRECTION | constant | dictconstant |
| QTA_SUBSTITUTION | constant | Substitutionscoresoftheepisodeprimitives |
| extract_features | function | Featuredictionaryofone(multivariate)series:everyfeatureofFEATURESforeverychannel("x0:mean"...)and,ifcross,thecorrelationsofthechannelpairs |
| feature_matrix | function | FeaturematrixofacollectionasapandasDataFrame(onerowperseries) |
| FEATURES | constant | tupleconstant |
| permutation_entropy | function | Permutationentropyoftheordinalpatternsoflengthorder(BandtandPompe,2002) |
| signature_features | function | Truncatedpathsignature(levels1..depth,depth<=3)ofamultivariateseriesviewedasapiecewiselinearpath |
| visibility_graph | function | Naturalvisibilitygraph(divideandconquer,O(Tlog⁡T)onaverage) |
| horizontal_visibility_graph | function | Horizontalvisibilitygraph:i<jarelinkedifeverysamplebetweenthemislowerthanboth |
| six_sigma_visibility_graph | function | SPC-zonelabelledhorizontalvisibilitygraph |
| spc_zones | function | Control-chartzoneofeverysample:"C","B","A"within1,2,3standarddeviations,"OUT"beyondthe3σcontrollimits(centerandσdefaulttothesamplemea |
| western_electric_rules | function | BooleanflagsofthefourWesternElectricrules:beyond3σ;2of3beyond2σononeside;4of5beyond1σononeside;8inarowononesideofthecenter |
| ordinal_partition_network | function | Directed,weightedtransitionnetworkoftheordinalpatternsoflengthorder(nodesarepatterns,e.g."012") |
| recurrence_network | function | 𝜀-recurrencenetwork:nodesare(delay-embedded)states,linkedifcloserthanepsilon(default:the10%quantileofthedistances) |
| graph_features | function | Summaryfeatures:meandegree,degreeentropy,clustering,assortativity,density;fordirectedgraphsthemeanin/outdegreeasymmetry;forzone-labelledgraph |
| recurrence_plot | function | Recurrenceplot |
| gramian_angular_field | function | Gramianangularfieldofaunivariateseriesrescaledto[-1,1](optionallyPAA-reducedton_binssamples) |
| markov_transition_field | function | Markovtransitionfield:entry(i,j)istheprobabilityofmovingfromthequantilestateofsampleitothatofsamplej |
| dft_coefficients | function | MagnitudesofthefirstDFTcoefficientsofeveryvariable(rows) |
| haar_dwt | function | Haarwaveletdecomposition(approximation,detailsperlevel)ofeveryvariable;seriesarezero-paddedtoapoweroftwo |
| chebyshev_coefficients | function | Chebyshevpolynomialcoefficientsofeveryvariable(CaiandNg,2004) |
| knn_profile | function | Indicesanddistancesoftheknearestsubsequencesofeverysubsequenceofwidthw |
| matrix_profile | function | Matrixprofile(nearest-neighbourdistance)anditsindex |
| auto_window | function | Subsequencewidthfromthefirstdominantautocorrelationpeakofeverychannel(medianoverchannels),boundedto[lo,hi](defaulthi=T/10) |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.4 mvtsa.segmentation: Segmentation



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| Segmentation | class | Asegmentationofoneseries |
| BaseSegmenter | class | Commoninterfaceofallsegmentationmethods |
| BaseCost | class | Interface:fit(X)thenerror(a,b)forthesamplesX[a:b] |
| CostL2 | class | Sumofsquareddeviationsfromthesegmentmean(piecewiseconstantmodel) |
| CostL1 | class | Sumofabsolutedeviationsfromthesegmentmedian(robusttooutliers) |
| CostNormal | class | Gaussiannegativelog-likelihoodwithsegment-wisemeanandfullcovariance,(b−a)log⁡detΣ^ab(uptoconstants) |
| CostLinear | class | Residualsumofsquaresofastraightlinefittedtoeveryvariableagainsttime(piecewiselinearapproximation,PLA;KeoghandPazzani,1998) |
| CostAR | class | Residualsumofsquaresofautoregressivemodelsofthegivenorderfittedtoeveryvariableinsidethesegment(detectschangesofthedynamicsofunivariates |
| CostPCA | class | Principalcomponentanalysisbasedhomogeneitycost |
| CostKernel | class | Kernelcost(HarchaouiandCappé,2007;Arlot,CelisseandHarchaoui,2019):dispersionofthesegmentinthefeaturespaceofakernel,@@M@@\{}sum_{i\{}inS}k_{ii |
| CostRegression | class | Model-basedcost:residualsumofsquaresofalinearregressionofthetargetsontheinputsinsidethesegment |
| COSTS | constant | Registryofsegmentcostsbyname |
| get_cost | function | Returnacostobjectfromaname(seeCOSTS)orpassaninstancethrough |
| BottomUp | class | Bottom-upsegmentationbygreedymergingofadjacentsegments |
| TopDown | class | Binarysegmentation:repeatedlysplitthesegmentwhosebestsplitreducesthetotalcostmost |
| SlidingWindow | class | Groweachsegmentfromitsstartuntilitscostexceedsmax_error(Keoghetal.,2001);suitableforstreamingdata |
| SWAB | class | SlidingWindowAndBottom-up(Keoghetal.,2001):bottom-upsegmentationinsideamovingbuffer,emittingtheleftmostsegment |
| OptimalPartition | class | Exactminimizationofthetotalcostforafixednumberofsegmentsbydynamicprogrammingoveragridofcandidatechangepoints |
| PELT | class | PrunedExactLinearTimesearch(Killicketal.,2012):minimizes∑icost(Si)+β(c−1)exactly,pruningcandidatesthatcanneverbeoptimal |
| WindowDiscrepancy | class | Slidingtwo-windowdiscrepancyd(t)=cost(t−w,t+w)−cost(t−w,t)−cost(t,t+w)andpeakpicking(Truong,OudreandVayatis,2020) |
| MergeTree | class | Hierarchyofsegmentationsproducedbybottom-upmerging |
| bic_penalty | function | BIC-typepenaltyforPELT:n_paramslog(T)sigma2 |
| PCASegmenter | class | SegmentationbythehomogeneityoflocalPCAmodels |
| DPCASegmenter | class | Process-dynamics-awaresegmentationwithdynamicPCA |
| KrzanowskiSegmenter | class | Off-linebottom-upsegmentationbythesimilarityofneighbouring(dynamic)PCAmodels |
| RecursivePCASegmenter | class | On-linesegmentationwithrecursive(dynamic)PCA |
| pca_segment_models | function | Fita(dynamic)PCAmodeltoeverysegmentofasegmentation |
| GGSegmenter | class | Fuzzysegmentationwithtime-constrainedPPCAclusters |
| monotone_labels | function | Contiguouscrispsegmentationthatagreesbestwithfuzzymemberships |
| FisherSegmenter | class | Segmentationofhistoricaldatabytheinformationtheycarryontheparametersofaprocessmodel |
| fisher_information | function | Fisherinformationmatrixofthesamples[a,b)fromthesensitivitiesS(T,p)or(T,n_outputs,p);Qistheinversemeasurement-errorcovarianceoftheoutpu |
| oed_criteria | function | OEDcriteriaofaFisherinformationmatrix |
| criterion_series | function | Moving-windowOEDcriterion:the"evaluatingtimeseries"ofDobos,BankóandAbonyi(2010) |
| finite_difference_sensitivities | function | Outputsensitivities∂y∕∂pbyforwardfinitedifferences |
| arx_sensitivities | function | Sensitivitiesoftheone-step-aheadpredictionofanARXmodel,ŷ(k)=∑iaiy(k−i)+∑jbju(k−d−j+1),withrespecttoitsparameters:th |
| BOCPD | class | Bayesianon-linechangepointdetection |
| GaussianHMMSegmenter | class | StatedetectionwithaGaussianHMM |
| ClaSPSegmenter | class | Recursivesegmentationbyclassificationscoreprofiles |
| FLUSSSegmenter | class | Regimeextractionwiththecorrectedarccurve(FLUSS) |
| clasp_profile | function | Classificationscoreprofileofoneseries(orofXrestrictedtoarange):entryiscoresthesplitbeforesubsequencei |
| arc_curve | function | Correctedarccurve(CAC)ofFLUSSfromamatrixprofileindex |
| StateSegmenter | class | Segment-then-clusterstatedetection |
| SparseGaussianStateSegmenter | class | TICC-stylestatedetectionwithsparseGaussianwindowmodels |
| segment_descriptors | function | Localmodelofeverysegment |
| segment_distance_matrix | function | Pairwisedistancesofsegmentdescriptors |
| NeighborMergeSegmenter | class | Bottom-upmergingofadjacentsegmentsbyapairwisedissimilarity |
| GraphBottomUp | class | Bottom-upmergingofconnectedregionsofagraph |
| ClassifierHomogeneity | class | Dissimilarityoftwosegmentsbyaclassifiertwo-sampletest |
| RegressionHomogeneity | class | Dissimilarityoftwosegmentsbycross-prediction |
| PredictiveSegmenter | class | Bottom-upsegmentationbypredictivehomogeneity |
| ConsensusSegmenter | class | Ensemblesegmentationbyboundaryagreement |
| boundary_agreement | function | Boundaryagreementprofileofalistofsegmentations(orchangepointarrays)ofthesameseries |
| cost_curve | function | Totalcostofthebottom-upsegmentationfor1..max_segmentssegments(onemergerun) |
| relative_reduction | function | RelativereductionrateRR(c)ofacostcurve |
| knee_point | function | Kneeofaconvexdecreasing(orconcaveincreasing)curve:thepointfarthestfromthechordbetweentheendpointsofthenormalizedcurve |
| permutation_test_segments | function | Permutationtestforthenumberofsegments |
| select_n_segments | function | Choosethenumberofsegmentsofacost-basedsegmentation |
| penalty_path | function | NumberofchangepointsfoundbyPELTforarangeofpenalties |
| StreamSegmenter | class | Windowedapplicationofabatchsegmentertoastream |
| CUSUMDetector | class | MultivariateCUSUMchangedetector |
| segment | function | One-linesegmentation:segment(X,"pca",n_segments=4) |
| SEGMENTERS | constant | Registryofsegmenternamesusedbysegment |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.5 mvtsa.warping: Warping and elastic similarity



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| dtw | function | DTWdistanceoftwo(multivariate)series |
| dtw_path | function | FullDTWresult:distance,optimalwarpingpath(L,2),localandaccumulatedcostmatrices |
| DTWResult | class | Distance,warpingpathandaccumulatedcostmatrixofonealignment |
| dtw_independent | function | IndependentmultivariateDTW:thesumoftheDTWdistancesofthevariables,eachwarpedseparately(DTW_I) |
| ddtw | function | DerivativeDTW:DTWoftheKeogh–Pazzaniderivativeestimates |
| wdtw | function | WeightedDTW:thelocalcostofcell(i,j)ismultipliedbywmax∕(1+exp⁡(−g(\|i−j\|−mc))),wheremcishalfofthelength;largephase |
| adtw | function | AmercedDTW:everynon-diagonal(warping)stepcostsanadditionalpenalty(HerrmannandWebb,2023) |
| shape_dtw | function | shapeDTW:DTWonlocalshapedescriptorsofeverysample;theoptimalpathisusedtoaccumulatetherawsampledistances(ZhaoandItti,2018) |
| fast_dtw | function | FastDTW(SalvadorandChan,2007):projectthepathfoundatacoarserresolution,expanditbyradiuscellsandrefine |
| lb_kim | function | LB_KimlowerboundofDTW(squaredEuclideanlocalcost):firstandlastsamples |
| lb_keogh | function | LB_Keoghlowerboundofband-constrainedDTW(squaredEuclideancost,equallengths):thedistanceofthecandidatefromtheenvelopeofthequery |
| subsequence_dtw | function | Bestwarpedmatchofqueryinsidealongerseries |
| local_cost_matrix | function | LocalcostmatrixC[i,j]=d(x_i,y_j) |
| window_mask | function | Admissiblecellsofthewarpingpath |
| STEP_PATTERNS | constant | NamesoftheDTWsteppatterns |
| lcss | function | LCSSdistance1−LCSS∕min(Tx,Ty) |
| edr | function | Editdistanceonrealsequences;withnormalizedividedbythelongerlength |
| erp | function | Editdistancewithrealpenalty;gapscostthedistancetothereferencevalueg(scalarorvector) |
| twed | function | Timewarpeditdistancewithstiffnessnuandeditpenaltylam;tx,tyaretimestamps(default:sampleindices) |
| msm | function | Move–split–mergedistancewithsplit/mergecostc;multivariateseriesarecomparedchannelbychannel(sum,theindependentstrategyofShifazetal.,2023) |
| soft_dtw | function | Soft-DTWvaluedtwγ=−γlog⁡∑Ae−⟨A,C⟩∕γ;tendstoDTWasγ→0 |
| soft_dtw_alignment | function | Soft-DTWvalueandtheexpectedalignmentmatrixE=∇Cdtwγ(C):afuzzywarpingpathwhoseentriesaretheprobabilitiesthattw |
| soft_dtw_divergence | function | Soft-DTWdivergencedtwγ(x,y)−12(dtwγ(x,x)+dtwγ(y,y))≥0,zeroiffx=y(Blondeletal |
| gak | function | GlobalalignmentkernelwithaGaussianlocalkernel |
| ncc | function | Coefficient-normalizedcross-correlationsequenceoftwoseries(summedoverthechannels),computedwiththeFFT;lengthT_x+T_y-1 |
| sbd | function | Shape-baseddistance1−maxwNCCw(x,y)ofk-Shape(in[0,2]);withreturn_shiftalsotheoptimalshiftofy |
| CBDTW | class | Correlation-baseddynamictimewarping(BankóandAbonyi,2012) |
| PLADistance | class | Dissimilaritiesofpiecewiselinearapproximations:MPLA,SPLAandthemixedMDPLAmeasure(BankóandAbonyi,2015) |
| MixedSegmentDistance | class | Weightedmultivariatesegmentdissimilarity(ageneralizationofMDPLA) |
| SegmentModel | class | Descriptorofonesegment:location,level,trendandcorrelationstructure |
| segment_models | function | DescriptorsofthesegmentsofX |
| segment_local_cost | function | Localcostmatrixbetweentwosequencesofsegmentmodels |
| segment_dtw | function | DTWovertwosequencesofsegmentmodels |
| segpca_distance | function | SEGPCAbaseline:equalnumbersofPCA-homogeneoussegmentscomparedindexbyindexwith1−sPCA(nowarping) |
| LOCAL_DISTANCES | constant | Namesofthelocaldissimilaritiesofsegmentmodels |
| align | function | Pairwisealignmentoftwosymbolsequences |
| align_episodes | function | Alignmentoftwoepisodesequences(Balaskó,BankóandAbonyi,2007) |
| episode_distance | function | Dissimilarity1−score∕10oftwoepisodesequences |
| episode_dtw | function | DTWoverepisodesequences(anmvtsaextension) |
| dba | function | DTWbarycenteraveragingofa(multivariate)collection |
| soft_dtw_barycenter | function | Soft-DTWbarycenterbyL-BFGSontheaverage’ssamples |
| medoid | function | Medoidofacollectionunderanydistancefunction |
| path_statistics | function | Statisticsofonewarpingpath(L,2) |
| tightness_of_warping | function | Tightnessofwarping(ToW)ofadatasetunderonelocaldissimilarity |
| warping_function | function | Warpingfunctionφ(i):themeanindexofthesecondseriesalignedtosampleiofthefirst |
| loo_1nn_accuracy | function | Leave-one-out1-NNaccuracyfromadistancematrix |
| learn_window | function | BandwidthmaximizingtheLOO1-NNaccuracy(ties:thenarrowest) |
| learn_segment_weights | function | Gridsearchoftheweightsofasegment-levelmeasure |
| ElasticEnsemble | class | 1-NNensembleofelasticdistances(afterLinesandBagnall,2015) |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.6 mvtsa.distances: Distances



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| euclidean | function |  |
| manhattan | function |  |
| chebyshev | function |  |
| correlation_distance | function | 1−roftheflattened(multivariate)series |
| cosine_distance | function |  |
| pca_distance | function | 1−swithaPCAsimilarityfactorofthetwowholeseries(notimealignment;seriesmayhavedifferentlengths) |
| DISTANCES | constant | Registryofdistancefunctionsbyname |
| get_distance | function | Distancefunctionfromaname(seeDISTANCES)oracallable |
| pairwise_distances | function | Distancematrixofacollection(orbetweentwocollections) |
| is_elastic | function | Whetheranamedmetricacceptsseriesofdifferentlengths |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.7 mvtsa.clustering: Clustering



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| TimeSeriesKMeans | class | k-meansfortimeseries |
| KShape | class | k-Shapeclustering(PaparrizosandGravano,2015) |
| KMedoids | class | k-medoidsbyPAM(BUILD+SWAP)onadistancematrix |
| FuzzyCMedoids | class | Relationalfuzzyc-medoids(Krishnapuram,Joshi,NasraouiandYi,2001) |
| HierarchicalClustering | class | Agglomerativeclusteringonadistancematrix |
| SpectralClustering | class | Spectralclusteringoftimeseries |
| DensityClustering | class | DBSCANorHDBSCANonatimeseriesdistancematrix(label-1=noise) |
| ConsensusClustering | class | Evidence-accumulationconsensusofseveralclusterings |
| coassociation_matrix | function | Fractionofpartitionsinwhichtwoobjectsshareacluster(noiselabels-1neverco-occur) |
| FeatureClustering | class | Clusterseriesbyfeaturevectors |
| SegmentClustering | class | Clusterthesegmentsofacollectionintorecurringregimes |
| TrajectoryClustering | class | Clusteringofobjectsmovinginacommonphasespace |
| neighborhood_preservation | function | MeanJaccardsimilarityofthek-nearest-neighboursetsofeverypairofobjectsalongtime |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.8 mvtsa.evaluation: Evaluation and validation



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| change_point_scores | function | Precision,recallandF1ofchangepointswithatolerancemargin |
| f1_score_cp | function | F1ofchangepoints(seechange_point_scores) |
| covering | function | Coveringofthetruesegmentationbythepredictedone:C(G,G′)=1T∑A∈G\|A\|maxA′∈G′J(A,A′)withtheJaccardindex@@M@@ |
| hausdorff | function | Hausdorffdistanceofthetwochangepointsets(infifexactlyoneisempty) |
| annotation_error | function | Absolutedifferenceofthenumbersofchangepoints |
| mean_boundary_error | function | Meandistanceofeverytruechangepointtothenearestpredictedone |
| state_scores | function | AdjustedRandindex,adjustedmutualinformationandnormalizedmutualinformationofper-samplestate(orsegment)labels |
| evaluate_segmentation | function | Allsegmentationscoresatonce |
| purity | function | Fractionofobjectsinthemajorityclassoftheircluster |
| matched_accuracy | function | Accuracyaftertheoptimalone-to-onematchingofclustersandclasses(Hungarianalgorithm) |
| clustering_scores | function | ARI,AMI,NMI,purityandmatchedaccuracy |
| silhouette | function | Meansilhouettewidthfromadistancematrix(noiselabel-1ignored) |
| dunn_index | function | Smallestbetween-clusterdistancedividedbythelargestclusterdiameter |
| partition_coefficient | function | Bezdek’spartitioncoefficientofamembershipmatrix(N,c) |
| partition_entropy | function | Bezdek’spartitionentropyofamembershipmatrix(N,c) |
| knn_accuracy | function | Leave-one-outk-NNclassificationaccuracyfromadistancematrix(1-the1-NNerrorrateoftheUCRexperiments) |
| precision_recall_curve_knn | function | Precisionatrecalllevelsr=1..r_items(Bankó,2015,Alg |
| mean_average_precision | function | Meanaverageprecisionofleave-one-outretrieval |
| segmentation_stability | function | Stabilityofasegmentationunderperturbations |
| clustering_stability | function | MeanpairwiseARIofclusteringsofrandomsubsamples,comparedontheobjectstheyshare |
| sensitivity | function | Runfactory(**{param:v})foreveryvalueandrecordthenumberofsegments,thechangepointsandanoptionalscore(segmentation) |
| friedman_nemenyi | function | FriedmantestandNemenyicriticaldifference |
| wilcoxon_holm | function | PairwiseWilcoxonsigned-ranktestswithHolm’scorrection;returnsapandasDataFrame(method_a,method_b,p_value,p_holm,significant) |
| Benchmark | class | Systematiccomparisonofmethodsondatasets |
| grid_search_segmenter | function | Gridsearchofsegmenterparameters |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.9 mvtsa.simplify: Simplification



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| smooth_states | function | Absorbrunsshorterthanmin_durationsamplesintoaneighbouringrun(thelongerneighbour),repeatedly,untilallrunsarelongenough |
| merge_short_segments | function | Removechangepointssothateverysegmenthasatleastmin_lengthsamples |
| prune_change_points | function | Removechangepointswhoseremovalincreasesthetotalcostbylessthanmin_gain(default:relativetimesthecostoftheunsegmentedseries),weakestfirst |
| reduce_segments | function | Coarsestlevelofabottom-upmergehierarchywhoseexplainedcostreductionisatleastkeepofthefinestlevel’s:@@M@@(cost_1-cost_c)/(cost_1-cos |
| simplify_pla | function | Piecewiselinearapproximationwiththefewestsegmentswhosemeansquarederrorpersamplestaysbelowmax_error |
| compression_report | function | Compressionratioandreconstructionerrorofapiecewiseconstant("mean")orlinear("linear")representation |
| reduce_components | function | ReturnacopyofafittedPCAModelkeepingthefewestcomponentsthatexplainexplainedofthevariance |
| select_prototypes | function | Indicesofrepresentativeseries:then_per_classmedoidsofeveryclass(orofthewholeset)underthedistancematrixD,selectedgreedily(k-medoidsBUILDs |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.10 mvtsa.explain: Explanation



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| boundary_contributions | function | Contributionofthevariablestoeverychange |
| describe_segments | function | Per-segmenttable:start,stop,length,state,means,standarddeviations,slopesandthevarianceexplainedbythefirstprincipalcomponentsofthesegment |
| explain_states | function | Decision-treeexplanationofstatelabels |
| transition_graph | function | Regimetransitionnetworkofastate-labelledsegmentation |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.11 mvtsa.mlops: Model operations



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| to_config | function | Dictionary{"class":"module.Class","params":{...}}ofanestimator |
| from_config | function | Rebuildanestimatorfromto_configoutput |
| save_config | function | Writeaconfiguration(ortheconfigurationofanobject)toJSONorYAML |
| load_config | function | ReadaJSONorYAMLconfigurationfile |
| AnalysisPipeline | class | Preprocess->segment->learnregimes->labelnewdata |
| save_model | function | Saveamodeldirectory(model.joblib,config.json,metadata.json) |
| load_model | function | Loadamodelsavedbysave_model;withverifythefilehashischeckedandawarningisraisedifthepackageversiondiffers |
| ModelRegistry | class | File-basedmodelregistry |
| ExperimentTracker | class | ExperimenttrackingwithalocalbackendandoptionalMLflowmirroring |
| data_fingerprint | function | SHA-256fingerprintofanarrayorcollection(shapeandvalues) |
| DataContract | class | Expectedpropertiesofinputdata |
| DriftMonitor | class | Batch-wisedriftmonitoringagainstreferencedata |
| population_stability_index | function | Populationstabilityindexofaunivariatefeature(bins:referencequantiles) |
| model_card | function | Markdownmodelcardofanmvtsamodel(writtentopathifgiven) |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.12 mvtsa.io: Import and export



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| from_dataframe | function | Series(T,n)andvariablenamesfromawidepandasDataFrame(sortedbytime_columnifgiven) |
| to_dataframe | function | WideDataFrameofaseries,optionallywithsegmentandstatecolumns |
| collection_from_long | function | Collectionfromalongtable(onerowpersample,id_columnperseries);returns(collection,labelsorNone,ids) |
| to_numpy3d | function | 3-Darrayofacollection |
| from_numpy3d | function | Collectionfroma3-Darray;trailingall-NaNsamplesareremoved |
| save_segmentation | function | WriteasegmentationtoJSON |
| load_segmentation | function |  |
| from_ruptures | function | Segmentationfromrupturesbreakpoints(lastelement=T) |
| to_ruptures | function |  |
| ruptures_segment | function | Runarupturesdetector(pipinstallruptures)andreturnanmvtsaSegmentation |
| to_spmviz | function | Symbolorepisodesequencesasanspmviz.SequenceDatabase(pipinstallspmviz);episodesarereplacedbytheirprimitivecodes |
| matrix_profile_stumpy | function | MatrixprofileofaunivariateserieswithSTUMPY(pipinstallstumpy):(profile,index) |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.13 mvtsa.viz: Visualization



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| plot_series | function | Smallmultiples:onepanelpervariable |
| plot_segmentation | function | Serieswiththesegmentsshaded(statecoloursifthesegmentationhasstatelabels),changepointsasverticallines,optionaltruechangepoints(dashed,att |
| plot_fuzzy_segmentation | function | Twopanels:theserieswiththecrispsegments,andthefuzzymembershipsofthesegmentsalongtime |
| plot_states | function | Statetimeline:onecolouredbarpersegment |
| plot_profile | function | Achangeprofile(ClaSPscore,FLUSSarccurve,BOCPDchangeprobability,boundaryagreement,similarity)withthedetectedchangepoints |
| plot_run_length | function | Run-lengthposteriorofBOCPD(logscale)withtheMAPrunlength |
| plot_cost_curve | function | Totalcostagainstthenumberofsegments,withtherelativereductionrateRR(c)asbarsonasecondaxis(Bankó,2015,Figures3.3and3.6) |
| plot_segmentogram | function | Segmentogram:everylevelofabottom-upmergehierarchyasonerow(top:onesegment,bottom:max_segments),segmentsdrawnasalternatingbands,changepoints |
| plot_boundary_agreement | function | Consensussegmentation:thechangepointsofeverymember(oneroweach)abovetheboundaryagreementprofile |
| plot_pca_statistics | function | HotellingT2andQofaPCAmodelalongtheserieswiththeircontrollimits |
| plot_segment_loadings | function | Heatmapoftheloadingsofoneprincipalcomponentofeverysegment(rows:variables,columns:segments):howthecorrelationstructurechangesfromsegmentto |
| plot_contributions | function | Stackedbarsofthevariablecontributionstoeverychangepoint(outputofboundary_contributions) |
| plot_transition_graph | function | Regimetransitionnetwork(transition_graph):nodesize=totalduration,edgewidth=transitionprobability |
| plot_alignment | function | Thetwoseries(yshifteddownbyoffset)withgreylinesjoiningthealignedsamples(Bankó,2015,Figure2.6) |
| plot_cost_matrix | function | Local(oraccumulated)costmatrixwiththeoptimalwarpingpathandthetwoseriesalongtheaxes |
| plot_alignment_uncertainty | function | Expectedalignmentmatrixofsoft-DTW(probabilitythattwosamplesarealigned)withthehardDTWpathontop |
| plot_warping_function | function | Warpingfunctionsofoneorseveralpaths,normalizedto[0,1],againstthediagonal |
| plot_segment_alignment | function | Segment-levelalignmentofcorrelation-basedDTW:bothserieswiththeirsegmentsascolouredbandsandthealignedsegmentsconnectedattheircentres |
| plot_average | function | Membersofacluster(grey)andtheir(DBAorsoft-DTW)average |
| sammon | function | Sammonmapping(Sammon,1969)ofadistancematrixbyNewton-typeiterations;returns(Y,stress) |
| fuzzy_sammon | function | FuzzySammonmapping(Feil,BalaskóandAbonyi,2007)forrelationalfuzzyclusterings:thedataaremappedsothattheirdistancestotheclusterprototypes(m |
| plot_dendrogram | function | Dendrogramofahierarchicalclustering |
| plot_cluster_prototypes | function | Onepanelpercluster:members(thin,grey),theirmean+-standarddeviationband(resampledtoacommonlength)andthecentreifgiven(centersisadictlab |
| plot_distance_matrix | function | Distancematrixheatmap,orderedbylabels("label"),bytheleavesofanaverage-linkagedendrogram("cluster")orasgiven |
| plot_embedding | function | 2-DmapofadistancematrixbySammonmapping,metricMDSort-SNE,colouredbylabels |
| plot_pla | function | Seriesanditspiecewiselinearapproximation;eachsegmentisannotatedwithitsslopeangle |
| plot_sax | function | z-normalizedseries,itsPAAandtheSAXsymbolswiththeGaussianbreakpoints |
| plot_episodes | function | Serieswithitsqualitativeepisodes:colouredbandslabelledbytheprimitivecodesand,abovethem,thetriangularglyphsoftherepresentationofCheungand |
| plot_recurrence | function | Recurrenceplot(thresholdedordistancematrix) |
| plot_visibility_graph | function | Seriesasbarswithitsvisibilityarcsdrawnabove;ifthegraphiszonelabelled(six_sigma_visibility_graph)nodesarecolouredbytheirSPCzoneandthecon |
| plot_critical_difference | function | Criticaldifferencediagram(Demšar,2006):methodsontheaveragerankaxis,withbarsjoiningmethodswhoseranksdifferbylessthanthecriticaldifference |
| plot_precision_recall | function | Precisionagainstrecalllevelsforseveralmeasures(Bankó,2015,Figures3.4–3.9);curvesmapsnamestotheoutputofprecision_recall_curve_knn |
| plot_metric_heatmap | function | Heatmapofadatasetxmethodtable(e.g.Benchmark.pivot)withthevaluesprinted |
| plot_stability | function | Boundaryfrequencyunderperturbations(segmentation_stability)withthereferencechangepointsandtheirsupport |
| segmentation_dashboard | function | One-pagesummaryofasegmentation:thesegmentedseries,thestatetimeline,thecostcurve(ifamergetreeisgiven)andthevariablecontributionstothech |
| BRAND | constant | strconstant |
| OKABE_ITO | constant | listconstant |
| CATEGORICAL | constant | listconstant |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.14 mvtsa.datasets: Data sets



|  |
|---|
| Name | Kind | Description |
|  |
|  |
|  |  |  |
| make_piecewise_stationary | function | PiecewisestationaryGaussianseries |
| make_correlation_switching | function | Segmentswithequalmeansandvariancesbutdifferentcorrelationstructure:ineverystatethevariablesaredrivenbyn_latenthiddenfactorsthroughadiffer |
| make_dynamic_switching | function | Lineartime-variantSISOsystemsofBankó(2015,Ch |
| make_regime_process | function | Recurringoperatingregimesofaprocess:everyregimehasitsownoperatingpointandlatentcorrelationstructure;theregimesrecurinrandomorderwithsmoo |
| make_energy_process | function | EnergymonitoringdatainthespiritofAbonyietal.(2013):thespecificenergyconsumption(column0,thekeyenergyindicator)dependslinearlyontheload |
| simulate_ph_cstr | function | pHneutralizationofastrongacidbyastrongbaseinacontinuousstirredtank(thepHcasestudyofBankó,2015,Ch |
| simulate_mma_cstr | function | IsothermalMMApolymerizationCSTR(fourstates,oneinput) |
| MMA_PARAMETERS | constant | KineticandoperatingparametersoftheMMApolymerizationreactor |
| make_cbf | function | Cylinder–Bell–Funneldata(Saito,1994):threeclassesofunivariatepatternswithrandomonset,durationandamplitude |
| make_synthetic_control | function | Syntheticcontrolchartpatterns(AlcockandManolopoulos,1999):normal,cyclic,increasingtrend,decreasingtrend,upwardshift,downwardshift |
| make_signatures | function | Syntheticon-linesignatures:pentrajectorieswithfivechannels[x,y,pressure,azimuth,altitude] |
| make_motion_collection | function | Multivariatemotion-likeseries(accelerometer+gyroscope):everyclassisanactivitywithitsownfrequencycontentandinter-channelphasepattern,withran |
| make_correlation_sequences | function | Collectionwhoseclassesdifferonlyinthesequenceofcorrelationstructures |
| make_dynamic_sequences | function | Collectionofinput–outputseries[u,y]ofafirst-ordersystemwhosetimeconstantfollowsaclass-specificsequenceofthreevalues(fast,medium,slow) |
| random_time_warp | function | Applyasmooth,monotonerandomtimewarpingtoaseries(andresampleittolength) |
| load_basic_motions | function | BasicMotions:6-channelactivityrecordings(seemoduledoc) |
| load_japanese_vowels | function | JapaneseVowels:12-channel,variable-lengthspeechdata |
| load_gunpoint | function | GunPoint:univariatehandtrajectories |
| load_bundled | function | Loadabundledcollection:(list_of_series,labels) |
| data_home | function |  |
| fetch_ucr_uea | function | Download(once)andloadaUCR/UEAarchivedataset |
| fetch_tssb | function | Download(once)andloadTSSBseries |
| read_ts_file | function | Reada.tsfileofthearchives:(list_of_series,labels) |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
|  |
