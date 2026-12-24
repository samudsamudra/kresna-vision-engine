# Mathematical formulation and research context

Let i index V (visual behavior), T (temporal movement), A (acoustic distress) and K (emergency keyword). The indication x_i and quality d_i lie in [0,1]. Base weights w=(0.35,0.20,0.20,0.25) sum to one. Valid availability a_i is zero for unusable observations and one otherwise. Evidence age is the nonnegative difference between bundle time and observation time.

Effective reliability is q_i=a_i d_i f_i, with linear freshness f_i=max(0,1-age/max_age). Rejected observations contribute no weight. Coverage C=sum_i w_i q_i is reported separately from the normalized score E=sum_i w_i q_i x_i / C. When C=0, E is undefined and the result is UNKNOWN. Missing observations do not become observed zeros. The default maximum age is 2 seconds, association window 1 second, minimum reliability .05 and minimum coverage .25.

Normalization can amplify an isolated weakly supported channel: a single x_V=0.9 with q_V=0.1 has E=0.9 but C=0.035. Coverage gating limits notification without concealing the instantaneous score. Reliability is a quality heuristic, not a calibrated probability of correctness.

The temporal update is S_t=(1-alpha_t)S_previous+alpha_t E_t with alpha_t=1-exp(-delta_t/tau), tau>0 in seconds. Initialize S to the first valid E; persistence can still delay notification. Duplicate/non-increasing timestamps cannot add temporal support. Missing input does not insert a zero into the filter. A sufficiently long interruption resets accumulated state. Large tau reduces some spikes and increases detection/recovery latency. A spike at initialization is not suppressed by EMA alone.

Grouping V/T and A/K is an experimental sensitivity analysis. Within each group g calculate E_g=sum(w_i q_i x_i)/sum(w_i q_i). Give that group mass h_g=0.5 max(q_i), then E_grouped=sum(h_g E_g)/sum(h_g). This uses equal cross-modal priors and caps group mass at the strongest member's reliability. Reported coverage remains C using the original four base weights, so grouping does not conceal missing support. This heuristic does not prove statistical independence, correct a covariance matrix or calibrate the output. Ordinary nested averaging using each group's original summed weight would be algebraically identical to direct averaging; the explicit group-mass policy avoids that identity but changes the prior and can harm performance.

```text
for each incident update:
    validate timestamps, ranges, provenance, freshness and association
    remove replayed / unusable evidence; calculate q and C
    if no valid effective evidence: return UNKNOWN without synthetic zero
    calculate direct or grouped E
    initialize/reset or update time-aware S
    evaluate coverage and source-validated strong-evidence rule
    apply persistence, hysteresis, recovery and notification cooldown
    return scores, weights, reasons and human-verification status
```

The provisional bands are LOW_INDICATION below .40, OBSERVATION [.40,.60), REVIEW_REQUIRED [.60,.80), URGENT_REVIEW [.80,1]. UNKNOWN expresses insufficient usable information. RESOLVED is an incident recovery transition, not a claim of public safety. Thresholds are experimental; their numerical values have no operational validation.

Default tau is 1 second and persistence .5 seconds. A candidate band must persist for the configured duration before a state change. Downward transitions retain the current band while S remains within the .05 hysteresis margin below its entry threshold. A transition from review directly to low emits RESOLVED once. Default notification cooldown is 10 seconds per incident; escalation can notify sooner. The fast track needs x>=.95, q>=.8, a fresh explicitly validated source and certain spatial association. It bypasses coverage and persistence, not input validation. Modality-specific override timestamps enforce its own cooldown. No valid observations leave prior accumulated state untouched; interruption longer than 5 seconds resets on a subsequent update. Live adapters must use one consistent timestamp domain.

Relevant established work:

* [Baltrušaitis, Ahuja and Morency, Multimodal Machine Learning: A Survey and Taxonomy](https://arxiv.org/abs/1705.09406) treats fusion, alignment and representation as distinct connected challenges. Decision-level fusion cannot compensate automatically for incorrect alignment.
* [Kittler et al., On Combining Classifiers, TPAMI 20(3), 1998](https://research.tudelft.nl/en/publications/on-combining-classifiers/) provides a theoretical framework for classifier combination and evaluates combination rules. ARETA's weighted aggregation is not claimed as a new invention.
* [Tax et al., Combining multiple classifiers by averaging or by multiplying?, Pattern Recognition 33(9), 2000](https://www.sciencedirect.com/science/article/pii/S0031320399001387) discusses assumptions behind product and averaging rules. Correlated evidence needs explicit treatment; multiplying indication complements is not a justified calibrated emergency probability here.
* [Multimodal Fusion on Low-quality Data: A Comprehensive Survey](https://arxiv.org/abs/2404.18947) organizes challenges including noise, incompleteness and varying quality. ARETA uses simple configurable reliability proxies rather than learning a quality model.
* [Wu et al., Deep Multimodal Learning with Missing Modality: A Survey](https://arxiv.org/abs/2409.07825) reviews missing-modality settings. This laboratory excludes missing evidence and reports coverage; it does not reconstruct absent modalities.
* [NIST, Single Exponential Smoothing](https://itl.nist.gov/div898/handbook/pmc/section4/pmc431.htm) describes established recursive exponential weighting and initialization choices. The elapsed-time coefficient used here adapts exponential decay to irregular updates.
* [Guo et al., On Calibration of Modern Neural Networks, ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) distinguishes predictive confidence and calibration. The logistic infrastructure reports held-out Brier score and ECE; numerical boundedness alone establishes no calibration.

References were verified through publisher, institutional or author preprint pages during implementation. This focused review is not an exhaustive novelty search.
