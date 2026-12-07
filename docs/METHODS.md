# Methods, units and limitations

## Experimental design and response surfaces

Factor settings are coded unless decoded explicitly. Full factorials balance all
combinations. The half fraction uses the defining relation I=x1×…×xk: resolution k,
so k=3 aliases main effects with two-factor interactions. It cannot estimate a full
quadratic surface. BBD supports only the standard pairwise 3/4-factor construction.
CCD rotatable alpha=(2^k)^(1/4) may produce physically infeasible axial settings;
use face-centered CCD or redesign the ranges. Randomization is seeded; blocks,
hard-to-change factors and restrictions require a separate experimental plan.

Quadratic OLS includes intercept, linear, squared and all two-factor terms. It
requires full rank and positive residual degrees of freedom. Code the factors to
improve conditioning. Inference assumes independent, approximately normal,
constant-variance errors. Overall regression ANOVA is not a termwise ANOVA table.
Lack-of-fit partitions residual sum of squares into pure error at exact replicated
settings and lack-of-fit; zero pure error or absent replicates prevents the test.
Repeated instrument readings are not independent experimental replicates.

Prediction output includes mean confidence and individual-observation prediction
intervals under OLS assumptions. A range check only enforces each factor's observed
min/max; it does not enforce the convex hull or prove support at joint combinations.

Individual desirability is 0 at an unacceptable response and 1 at the desired
threshold; target goals rise then fall piecewise. Positive shape exponents control
curvature. Overall desirability is the weighted geometric mean. Differential
evolution searches user bounds reproducibly. A candidate may fall on an untested
combination, at a boundary, or on a flat desirability plateau. The convergence flag
does not certify a unique/global optimum. Verify feasibility, intervals and new
confirmation batches. There are no mixture constraints or predictive robustness
claims in this release.

## QbD

FMEA uses RPN=severity×occurrence×detection on a declared 1–10 scoring scheme.
High detection score means hard to detect. Products of ordinal scores have limited
meaning; review severe hazards independently even when RPN is small. Templates
connect QTPP, CQAs, CMAs, CPPs, rationale and control strategy. They do not establish
compliance. Pointwise screening reports whether predicted means meet limits;
it ignores prediction uncertainty and is not an approved or validated design space.

## Rheology

Steady flow: power-law stress τ=K·γdot^n; Herschel–Bulkley τ=τ0+K·γdot^n.
Stress is Pa, shear rate s^-1, K has Pa·s^n. For power-law flow n<1 denotes
shear thinning and n>1 thickening within the fitted range, not a universal material
classification. HB τ0 is an extrapolated fitted yield stress, not a direct measurement.

Cross viscosity η=η∞+Δη/[1+(λ·γdot)^m], with η0=η∞+Δη; η in Pa·s,
λ in s. Fits constrain nonnegative coefficients and exponents in [0,5]. Data
must span sufficient rate range to identify plateaus and parameters. Unweighted
least squares uses original units; heteroscedastic data may need another model.
Parameter standard errors use a local covariance approximation; ill-conditioning,
boundary parameters, measurement errors and model misspecification invalidate
simple uncertainty interpretations. Inspect residuals and rate-range dependence.

Oscillatory: |G*|=sqrt(G′²+G″²), tanδ=G″/G′, |η*|=|G*|/ω.
ω=2πf in rad/s (not Hz); moduli are Pa. Measurements should lie in the LVR.
LVR detection uses a stable initial G′ baseline and a user-specified relative
tolerance (default 5%). It reports the last accepted point before the first
departure; no observed departure means only that the tested range did not find it.
The criterion is a heuristic and ignores measurement uncertainty and G″.

Crossovers use linear interpolation between sampled points; equality over an
interval is rejected as ambiguous. G′=G″ depends on measurement frequency and
protocol and alone is not a universal gel point. Split heating/cooling branches.
Hysteresis is the signed integral of up-minus-down stress over a shared increasing
rate grid (Pa/s); it is protocol-dependent and alone does not demonstrate thixotropy.

## Release

Use cumulative fractional release F=M(t)/M∞ with a known denominator, not percent
or normalization to the last point. Time units are explicit and consistent.
The four implemented equations assume zero release at t=0:

| Model | Equation | k units |
|---|---|---|
| Zero order | F=k·t | time^-1 |
| First order | F=1−exp(−k·t) | time^-1 |
| Higuchi | F=k·sqrt(t) | time^-1/2 |
| Korsmeyer–Peppas | F=k·t^n | time^-n |

Higuchi requires appropriate diffusion-dominated matrix and sink conditions,
with negligible swelling/erosion; fitting it to swelling gels does not validate
those assumptions. Peppas fits only t>0 and 0<F<=0.60, with n bounded [0,3];
geometry affects interpretation and the software does not assign mechanisms.
Models can exceed F=1 outside the fitted range; extrapolation is not supported.
Burst-release intercepts and incomplete-release asymptotes are not fitted.

All fits minimize original-scale unweighted residuals. RMSE uses SSE/n, not a
residual standard error. Gaussian AIC uses k=p+1 including residual variance;
AICc is undefined for n<=k+1. Constants common to identical datasets are omitted.
An exact fit is numerically floored in the log term. Compare criteria only on the
same rows and response scale with the same error assumptions; Peppas typically
uses fewer rows. Cumulative observations have correlated errors, limiting standard
least-squares inference and AIC interpretations. R² alone is not mechanism evidence.

Sampling correction assumes equal withdrawals followed by equal drug-free
replacement, complete mixing, constant vessel volume and no degradation:
M_n=V·C_n+v·sum(C_i for i<n). The returned fraction is not clipped; >1 should trigger
mass-balance review. Other sampling schedules require different corrections.

## Statistics

Select the test from the design and estimand before viewing significance results.
Independence and appropriate experimental units cannot be verified by software.
Technical replicates are not extra animals, donors or independently made batches.
Missing values are rejected, never silently dropped. Paired arrays must use identical
subject order. Sign conventions are a-minus-b and all tests are two-sided.

Welch t uses separate variances and Satterthwaite df; Student t uses pooled variance.
Paired t analyzes differences. Their mean-difference confidence intervals use t
quantiles. Independent tests report descriptive pooled Cohen d even for Welch
(not an equal-variance claim); paired t reports dz. Neither includes effect-size
uncertainty in v0.1. Descriptive mean CIs also assume independent approximately normal
observations. Shapiro–Wilk is diagnostic; p>0.05 does not establish normality.
Review Q–Q plots and residuals. Normality checks are not automatic test selectors.

Mann–Whitney concerns distribution/rank differences; a median-shift interpretation
needs equal-shape assumptions. Wilcoxon signed-rank requires symmetric differences.
SciPy chooses exact/asymptotic calculations where applicable, including tie handling.
Classical one-way ANOVA and Tukey assume independent, approximately normal,
equal-variance errors. Kruskal–Wallis is a rank-based omnibus test. Brown–Forsythe
(median-centered Levene) is reported as a variance diagnostic, not an automatic gate.
No repeated-measures, two-way, mixed-model, automatic outlier deletion or automatic
post-hoc selection is implemented. Pre-specify multiplicity handling and report
effect estimates and intervals alongside p-values.

## References and implementation sources

- [NIST: Response surface designs](https://www.itl.nist.gov/div898/handbook/pri/section3/pri336.htm)
- [NIST: Box–Behnken designs](https://www.itl.nist.gov/div898/handbook/pri/section3/pri3362.htm)
- [ICH Q8(R2), via EMA](https://www.ema.europa.eu/en/scientific-guidelines/ich-q8-r2-pharmaceutical-development)
- [Anton Paar: amplitude sweeps](https://wiki.anton-paar.com/en/amplitude-sweeps/)
- [Comparative statistical analysis of release kinetics models (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8912140/)
- [SciPy independent t-test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html)
- [Statsmodels OLS](https://www.statsmodels.org/stable/regression.html)

These references support method context; they do not validate this implementation.
No references, DOIs, scientific results or predictive accuracy claims are invented.
