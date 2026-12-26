# HFB amplitude and task-responsive bipolar pairs

`run_preprocessed_analysis.m` enables HFB extraction and screening alongside
the existing PSD analysis. `EnableHFB=false` remains the default for other
callers. The implementation uses the supplied sections 2.5 and 2.6, with
adjacent bipolar referencing as explicitly requested. No patient workbook
is recalculated simply by updating the code.

## HFB extraction

After the selected preprocessing, each continuous bipolar signal is filtered
in five bands: **70–90, 90–110, 110–130, 130–150, and 150–170 Hz**.
Each FIR has order 138 (139 coefficients), a symmetric Hamming window, and
unit gain at its band center. Sampling at 400 Hz supports all five bands.

The supplied text does not specify how its zero-phase FIR was implemented.
Here it is a **single centered convolution**, compensating the 69-sample
linear-phase delay. Using forward/reverse `filtfilt` would instead square the
magnitude response and double the effective order. Reflection padding is
applied at the full recording boundaries. Filtering and the Hilbert transform
precede trimming to the selected experiment interval; they are not restarted
at each stimulus or at the experiment boundary.

For band k and time t:

```text
E_k(t) = abs(hilbert(FIR_k(bipolar_signal)))
mu_k = mean(E_k(t) over the selected experiment/run)
R(t) = mean_k(E_k(t) / mu_k)
HFB(t) = R(t) * mean_k(mu_k)
```

`R(t)` is dimensionless. `HFB(t)` has the same voltage units as the input:
the pipeline uses **µV** (divide by 1,000,000 for volts). It is an amplitude
envelope, not PSD, squared power, or a reconstruction of the raw waveform.
The bandwise normalization reduces dominance by lower-frequency components;
it does not fit or remove a power-law model explicitly.

The mean reference is the selected run, rather than the full EDF, because
the request analyzes a specified experiment. The whole-run mean of `R(t)`
is **1 by construction**, so that number cannot identify activation.
Numerically absent bands are not divided by a fabricated floor: extraction
reports them as unavailable. The relative detection tolerance is recorded.

## Z-scores and statistical screening

HFB uses the newly requested windows, independently of PSD's 500 ms windows:

| Analysis | Before trigger | After trigger |
| --- | --- | --- |
| PSD and per-frequency baseline ratios | −500 to 0 ms | 0 to 500 ms |
| HFB task-responsiveness test | −400 to 0 ms | 0 to 800 ms |

Intervals are half-open: the trigger-aligned sample belongs to the after
window. Native DC onset times are retained, then aligned to the first output
sample at or after onset. Only complete HFB windows inside the requested run
enter the test. HFB evaluates the run's native triggers independently of
whether a trigger was eligible for PSD.

For each bipolar pair, pool the HFB amplitude samples in the **complete
trials' −400–0 ms windows**. Calculate their arithmetic mean and sample
standard deviation (N−1 denominator), then standardize the run:

```text
Z(t) = (HFB(t) - pooled_baseline_mean) / pooled_baseline_SD
before_i = mean(Z(t) in trial i's −400–0 ms window)
after_i  = mean(Z(t) in trial i's 0–800 ms window)
d_i = after_i - before_i
t = mean(d_i) / (std(d_i) / sqrt(number_of_complete_trials))
df = number_of_complete_trials - 1
```

Overlapping baseline windows contribute once per trial, including repeated
samples. This does not make overlapping trials statistically independent.
The paired test uses **one difference per trial**, not individual time
samples as independent observations. All trial means for a pair use the
same baseline mean and SD. This affine z-score conversion does not change
its paired t-test p-value, but makes the effect size interpretable in
baseline standard-deviation units.

Calculate two-sided p-values, then apply Benjamini–Hochberg across **all valid
bipolar-pair p-values in this subject's run**, with `HFBFDRAlpha=0.05` by
default. No electrode is selected by uncorrected p before FDR. Invalid tests
remain unavailable and the number of tests in the correction is recorded.
For a future analysis combining multiple runs of one subject, first combine
the prespecified subject-level tests into one FDR family; separate calls do
not pool runs or subjects automatically.

- **Significant increase:** FDR-adjusted p ≤ 0.05 and mean after > mean before.
- **Significant decrease:** FDR-adjusted p ≤ 0.05 and mean after < mean before.
- **Not significant:** a valid test that does not meet the FDR threshold.
- **Not tested:** insufficient complete trials, zero baseline variation,
  unavailable envelopes, or a degenerate variance estimate.

An all-zero difference yields p=1. Constant nonzero differences have a
degenerate variance estimate and are reported as unavailable. This avoids
mistaking numerical roundoff for evidence. The paired t-test assumes
independent trial differences with an appropriate sampling distribution;
subject-level FDR does not itself establish that assumption or eliminate
dependence between adjacent pairs that share a contact.

## Output and interpretation

The workbook adds HFB columns to **Summary**, plus **HFBSummary** and
**HFBTrials** sheets with numeric values and statuses. The MAT result retains
the continuous selected-run HFB amplitude, normalized envelope, and `ZScore`,
its sample rate/time origin, band means, filter coefficients, and normalization settings.
Raw PSD and its pre-trigger per-frequency normalization remain separate.
The configured runner also enables `ComputeWholeTaskPSD`: the mean spectrum
over 500 ms windows covering the entire selected run, with the same PSD
baseline as the trigger comparisons. `WholeTaskSummary` reports both bands.

To find picture-naming activations, use **`HFBActivation=true` in Summary**
(`Activation` in HFBSummary), together with `HFBMeanChangeZ` and
`HFBFDR_QValue`. A significant decrease
is task-responsive too, but does not indicate an amplitude increase. These
are research screening results, not clinical localization decisions.

The preprocessing notches at 100 and 150 Hz also affect the HFB bands. They
are retained as requested and applied consistently before envelope extraction.
Zero-phase filtering spreads abrupt changes in both time directions, and
edge/artifact flags should be considered when interpreting trigger effects.

## Validation and implementation references

In MATLAB, with this directory on the path:

```matlab
assertSuccess(runtests('tests_hfb_envelope.m'));
assertSuccess(runtests('tests_hfb_statistics.m'));
assertSuccess(runtests('tests_hfb_pipeline.m'));
```

- [MATLAB FIR design and order convention](https://www.mathworks.com/help/signal/ref/fir1.html)
- [MATLAB Hilbert analytic signal](https://www.mathworks.com/help/signal/ref/hilbert.html)
- [Forward/reverse filter response](https://www.mathworks.com/help/signal/ref/filtfilt.html)
- [Paired t-test](https://www.mathworks.com/help/stats/ttest.html)
- [Benjamini–Hochberg option and distinction from Storey FDR](https://www.mathworks.com/help/bioinfo/ref/mafdr.html)
