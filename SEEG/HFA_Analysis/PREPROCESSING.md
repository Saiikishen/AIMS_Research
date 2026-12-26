# Optional line-noise screening and 400 Hz preprocessing

This profile implements the supplied preprocessing description with adjacent
bipolar referencing, as requested. It is opt-in: the existing analyses and
saved Subject 1–3 workbooks have not been recalculated or overwritten.

## Processing order

1. Apply the configured contact selection and manual exclusions. Contacts
   identified as epileptic, resected, or spectrogram outliers must be supplied
   in `ExcludeLabels`; these categories are not inferred automatically.
2. Screen the selected, calibrated, unreferenced depth contacts for excessive
   50 Hz activity. Exclude scalp, DC, reference, and auxiliary channels from
   this pool. Screening uses the complete continuous recording.
3. Remove rejected contacts from the montage. Form only consecutive adjacent
   bipolar pairs. A rejected contact removes both pairs touching it; contacts
   on either side of a gap are never connected.
4. Resample the continuous signed bipolar signals to 400 Hz with an
   anti-aliasing FIR. Apply a zero-phase 0.5–195 Hz Butterworth bandpass,
   followed by zero-phase notches at 50, 100, and 150 Hz.
5. Compute the PSD and frequency-specific baseline normalization on the
   processed signals. Use identical processing for baseline and task windows.
6. When `EnableHFB=true`, extract the five-band 70–170 Hz Hilbert amplitude
   and screen trial responses using paired t-tests and subject/run-level
   Benjamini–Hochberg FDR. See [HFB method](matlab_high_gamma_interval/HFB.md).

The 50 Hz peak-filter output is a **quality-control branch only**. It is not
the signal used for PSD or HFB. This rectified 50 Hz trace is used only for QC;
HFB obtains its own analytic-signal envelopes from the signed bipolar signal.
DC trigger detection continues to use the unfiltered, native-rate signal.
Trigger times remain relative to the original EDF. Epochs are aligned to the
first 400 Hz sample at or after each detected onset, with the offset reported.

## Explicit settings not specified in the supplied passage

The passage does not state peak-filter bandwidth, peak-filter direction,
bandpass order, notch bandwidth, or the center used in the mean absolute
deviation. The implementation documents these choices; it does not claim an
exact reproduction of the paper's unpublished parameters.

| Setting | Configured starting value |
| --- | --- |
| Peak frequency | 50 Hz |
| Peak filter | SciPy `iirpeak`, second order |
| Peak Q | 30, corresponding to a 50/30 Hz -3 dB bandwidth |
| Peak application | One causal pass with zero initial state; no sample trimming |
| Channel metric | Mean absolute peak-filter output, in µV |
| Threshold multiplier | 10 |
| Absolute-deviation center | Arithmetic mean of the pooled rectified samples |
| Output sample rate | 400 Hz, with upsampling prohibited |
| Bandpass | 0.5–195 Hz, fourth-order Butterworth prototype |
| Analysis-filter direction | Forward and reverse, zero phase |
| Notch Q | 30 for each second-order notch |
| Referencing | Adjacent bipolar, not Laplacian |

The bandpass transformation has order eight for a fourth-order prototype;
forward/reverse filtering squares its magnitude response. A filter cutoff is
not a flat-passband guarantee: power near 195 Hz is attenuated. With Q=30,
the notch bandwidths differ by harmonic (50/30, 100/30, and 150/30 Hz).

Let `z_c` be the absolute 50 Hz peak-filter output for contact `c` and let
`Z` concatenate all those outputs:

```text
metric_c = mean(z_c)
deviation = mean(abs(Z - mean(Z)))
threshold = median(Z) + 10 * deviation
reject contact c if metric_c > threshold
```

This is **mean** absolute deviation, not median absolute deviation. Both the
channel metric and threshold have amplitude units. The implementation does
not replace the requested amplitude metric with squared power.

For large EDFs, the Python quality-control wrapper creates a temporary
disk-backed pool and computes the exact pooled median and deviation. It does
not subsample the distribution. The temporary file needs about eight bytes
per selected contact-sample and is removed after screening. The EDF is opened
read-only and never edited.

## Frequency bands and interpretation

Use **50–150 Hz** and **150–195 Hz** with this profile. At 400 Hz, Nyquist is
200 Hz, so the previous 150–256 Hz range is rejected rather than silently
truncated. A 500 ms epoch contains 200 samples and gives 2 Hz PSD bins:

- 50–150 Hz: 51 inclusive bins.
- 150–195 Hz: 23 bins, at 150, 152, …, 194 Hz. There is no 195 Hz bin.

The 150 Hz bin belongs to both requested bands. Notch-attenuated bins remain
in the configured bands, including in the normalization and peak search;
the method does not introduce an unrequested frequency-exclusion mask.
Baseline values that are nonpositive or nonfinite remain unavailable rather
than receiving an arbitrary denominator floor.

Slow high-pass filters and forward/reverse filtering can spread transients.
The new profile uses a longer recording-edge flag in the MATLAB results;
that flag is an advisory allowance, not a guarantee of artifact-free data.
Automated line-noise screening is not a substitute for inspection of other
artifacts or for statistical tests of activation.

## Entry points

- `matlab_high_gamma_interval/run_preprocessed_analysis.m`: opt-in MATLAB
  runner configured for the previously aligned Subject 3 picture-naming run.
  PSD normalization uses `NormalizationBaseline="pretrigger"`: the average
  spectrum of complete selected 500 ms pre-trigger windows. HFB is enabled
  separately with its own run-mean normalization and baseline z-scores.
  `ComputeWholeTaskPSD=true` also covers the selected run with 500 ms
  periodograms, evenly spacing starts so that both boundaries are covered.
  The same pre-trigger baseline spectrum normalizes every task PSD bin.
  Review the EDF location, contact selection, and timing before running.
- `matlab_high_gamma_interval/seeg_high_gamma_psd.m`: main MATLAB pipeline.
- `line_noise_qc_edf.py`: read-only EDF screening called by MATLAB; requires a
  Python installation with NumPy and SciPy.
- `preprocessing.py`: standalone SciPy screening and analysis-filter helpers.

The MATLAB analysis path uses Signal Processing Toolbox resampling/filtering;
the Python helper uses SciPy's corresponding algorithms. Their anti-alias
filter designs and edge padding are not assumed to be bit-for-bit identical.
Record the engine and its settings when comparing newly generated results.

## Tests and references

From the repository root:

```text
python -m unittest SEEG.HFA_Analysis.test_preprocessing SEEG.HFA_Analysis.test_line_noise_qc_edf -v
```

In MATLAB, after adding the MATLAB analysis folder to the path:

```matlab
assertSuccess(runtests('tests_preprocessing.m'));
assertSuccess(runtests('tests_normalization.m'));
assertSuccess(runtests('tests_hfb_envelope.m'));
assertSuccess(runtests('tests_hfb_statistics.m'));
assertSuccess(runtests('tests_hfb_pipeline.m'));
```

- [SciPy iirpeak: Q and bandwidth](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.iirpeak.html)
- [SciPy anti-alias resampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)
- [SciPy iirnotch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.iirnotch.html)
- [SciPy forward/reverse SOS filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html)
- [MathWorks mean versus median absolute deviation](https://www.mathworks.com/help/stats/mad.html)
