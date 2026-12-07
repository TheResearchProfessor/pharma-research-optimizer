# Research essentials across disciplines — v0.2.0

This layer provides recurring research methods useful in biology, chemistry,
physics, materials science, engineering, environmental science and quantitative
social research. Applicability depends on the experimental design and assumptions,
not the researcher's department. It does not implement every discipline-specific
method or replace specialist validation.

## Shared workflow

1. Define the question, estimand, independent experimental unit and measurement units.
2. Plan sample size from a justified effect size; randomize when the design permits.
3. Keep immutable raw data and a data dictionary; audit inputs without deleting flags.
4. Calibrate instruments and quantify uncertainty where appropriate.
5. Choose analysis from the design, inspect assumptions, and address multiplicity.
6. Export results with settings, random seed, software versions and input SHA256.
7. Confirm important findings independently and retain deviations and limitations.

| Tool | Typical applications | Important boundary |
|---|---|---|
| Data quality | Lab measurements, field samples, survey extracts, simulation tables | Flags are not automatic exclusion or imputation decisions |
| Unit conversion | Length, mass, volume, time, pressure, energy, force, amount, temperature and concentrations | Explicit registry only; no dimensional inference or missing molecular-weight assumptions |
| Linear calibration | Sensor response, absorbance standards, instrument reference curves | Negligible x error; linear, independent, constant-variance response errors |
| Uncertainty propagation | Derived physical quantities and measurement budgets | First-order local approximation with correctly scaled covariance |
| Power planning | Two independent groups or matched pairs for a t-test | Not a cluster, survival, equivalence or repeated-measures calculator |
| Allocation | Samples, independent batches or experimental units, optionally stratified | Seeded randomness does not provide blinding or allocation concealment |
| Correlation | Prespecified linear or monotonic association | Association does not establish causation; inference has distributional assumptions |
| Bootstrap | Mean/median uncertainty for IID experimental units | No block/cluster bootstrap; percentile coverage can be poor in small/discrete samples |
| Multiplicity | Families of prespecified hypotheses | Holm controls FWER; BH needs independence or suitable positive dependence for FDR guarantees |

## API examples

```python
from pharma_optimizer.data_quality import audit_table
from pharma_optimizer.units import convert
from pharma_optimizer.planning import ttest_sample_size, allocate_groups
from pharma_optimizer.measurement import propagate_uncertainty
from pharma_optimizer.inference import adjust_pvalues

audit = audit_table({"measurement": [1, 2, None, "invalid"]}, numeric_columns=["measurement"])
assert convert(1, "mg/mL", "g/L") == 1
plan = ttest_sample_size(0.5, design="independent", power=0.8, attrition=0.1)
allocation = allocate_groups([f"S{i}" for i in range(12)], ["A", "B"], seed=42)
uncertainty = propagate_uncertainty([1, 1], [[4, 1], [1, 9]])
adjusted = adjust_pvalues([0.01, 0.04, 0.03, 0.2], method="holm")
```

Data audit CLI:

```text
pharma audit data/synthetic_research.csv --numeric reference signal --id-column sample_id --output analysis-output/audit.json
```

See notebooks 07–11 for worked examples and `examples/research_workflow.py` for a
complete reproducible analysis. The existing pharmaceutical API remains available.

## Method details

**Data quality.** Missing values use pandas' missing-value semantics; empty strings
are not silently treated as missing. Numeric checks report failed conversions,
infinities, constants and user-specified range violations. Duplicate flags include
all matching row positions. Outlier flags use Q1−1.5·IQR and Q3+1.5·IQR; flags can
occur even with zero IQR and are not an exclusion rule. Positions are zero-based.
No input data are modified. No automatic unit or experimental-unit inference occurs.

**Units.** Labels are case-sensitive and explicitly enumerated in `units.UNITS`.
Conversion uses reference=value×scale+offset. Absolute Celsius and Fahrenheit
temperatures include offsets; differences do not. Absolute temperatures below 0 K
are rejected (small rounding tolerance). Mass and amount concentration are separate
dimensions. Molecular weight, density and angular-frequency factors are not inferred.
Unsupported compound expressions are rejected rather than guessed.

**Calibration.** The fitted relation is response=intercept+slope×reference, with
unweighted OLS. Forward predictions include mean confidence and observation
prediction intervals. Extrapolation outside the reference range is rejected.
Inverse estimates use (response−intercept)/slope, without an inverse uncertainty
interval; inversion is rejected if the slope's 95% interval includes zero. This
does not replace errors-in-variables, weighted calibration, blank correction,
detection-limit studies, or instrument qualification.

**Uncertainty.** With local sensitivity vector g and covariance C, the standard
uncertainty is sqrt(gᵀCg). C must be symmetric positive semidefinite and consistent
with input units. Correlations matter: independent root-sum-of-squares is only the
diagonal-C special case. The result is a standard uncertainty, not an expanded
uncertainty or confidence interval. Large nonlinear effects require another method.

**Planning.** Sample size is solved with statsmodels' noncentral-t power methods
and rounded upward; achieved power is recalculated at the integer sample size.
Independent groups use equal allocation and standardized difference/pooled SD.
Paired analysis uses difference/SD of differences and counts complete pairs.
For pairs formed from two different individuals, a pair count is not the individual
recruitment count. Inflation ceil(n/(1−attrition)) is an expectation, not a guarantee.
Planning effect sizes must be scientifically justified before observing outcomes.
The allocation function balances group counts within strata to within one; many
small strata can yield overall imbalance. Group names, seed and input order are
part of the reproducibility record. Seeded allocation is predictable and not blinded.

**Inference.** Pearson and Spearman methods must be selected explicitly. Pearson
p-values require appropriate bivariate distribution assumptions; Spearman uses
asymptotic p-values that may be inaccurate for small samples or many ties. No
automatic test selection occurs. Percentile bootstrap resamples complete IID rows,
with deterministic seed, mean/median choice and bounded compute limits. No automatic
cluster handling is claimed. Multiplicity corrections retain original p-value order;
choose the full hypothesis family before inspecting results. A nonsignificant
adjusted p-value is not evidence that an effect is absent.

## Reproducible reports and long-term maintenance

JSON reports contain the package version, UTC timestamp, Python/library versions,
analysis settings and an optional raw-file hash. They do not collect usernames,
machine paths or host identifiers. A hash records identity, not data quality or
authenticity. Keep raw data separately; do not put private data in public examples.
Exact reruns require the same data, code, dependency versions and random settings.

The project favors established equations, small modules, documented assumptions
and reference tests. CI exercises supported platforms. No software remains correct
or secure forever without maintenance; new dependency releases and scientific use
cases still need review. This release adds no paid services or network-dependent
analysis and does not schedule unattended changes.

## References

- [BIPM: SI Brochure](https://www.bipm.org/en/publications/si-brochure)
- [NIST TN 1297: law of propagation of uncertainty](https://www.nist.gov/pml/nist-technical-note-1297/nist-tn-1297-appendix-law-propagation-uncertainty)
- [Statsmodels: independent t-test power planning](https://www.statsmodels.org/v0.14.4/generated/statsmodels.stats.power.TTestIndPower.solve_power.html)
- [Statsmodels: paired/one-sample t-test power](https://www.statsmodels.org/stable/generated/statsmodels.stats.power.TTestPower.solve_power.html)
- [Statsmodels: multiple-testing corrections](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html)
- [SciPy: Pearson correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html)
- [SciPy: Spearman correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)

References describe methods, not external validation of this software.
