# EDF channel similarity

`edf_similarity.py` compares all pairs of selected channels in a continuous EDF or EDF+ recording. It produces numerical results, similarity matrices, and PNG plots. It supports different channel sample rates, voltage-unit conversion, optional filters, interval selection, and sliding windows.

## Quick start

Use Python 3.10 or newer. Put `edf_similarity.py` and `requirements.txt` in the same folder, open a terminal there, and run:

```bash
python -m pip install -r requirements.txt
python edf_similarity.py "recording.edf" --list-channels
python edf_similarity.py "recording.edf" --channels 0 1 2 3 --out results
```

Replace the file path and zero-based channel indices with your own. Quote paths containing spaces. On Windows, `py` can replace `python` if that is how Python is installed.

To compare all channels except obvious status/trigger labels:

```bash
python edf_similarity.py "recording.edf" --out all_channels_results
```

Selecting comparable channels explicitly is usually preferable: a slow auxiliary channel reduces the default sampling rate for the entire comparison. The script does not assume the recording is EEG and does not change the reference of your channels.

## What the measures mean

| CSV column | Meaning | Interpretation |
|---|---|---|
| `pearson_r` | Linear similarity of simultaneous waveforms | +1: same shape; 0: no linear relationship; -1: inverted shape. Gain and offset do not affect it. |
| `spearman_r` | Correlation of sample ranks | Detects monotonic relationships, including nonlinear ones; range -1 to +1. |
| `cosine_similarity` | Angle between the original sample vectors | Range -1 to +1; sensitive to mean offsets. Large DC offsets can dominate. |
| `rmse` | Root mean square amplitude error | 0 is exact agreement; lower is better. Check `amplitude_unit`. |
| `mae` | Mean absolute amplitude error | 0 is exact agreement; less sensitive to large errors than RMSE. |
| `z_rmse` | RMSE after independently z-scoring each channel | 0: matching shape; 2: inverted shape. Equals `sqrt(2 - 2*pearson_r)`, so it is not independent evidence. |
| `lag_peak_r` | Signed Pearson correlation at the strongest absolute correlation within the lag limit | Distinguishes matching and inverted shapes after a shift. |
| `lag_peak_abs_r` | Absolute value of that peak | 0 to 1; a high value can represent an inverted match. |
| `lag_seconds` | Delay at the strongest lagged match | Positive means channel B follows channel A; negative means B leads A. |
| `nmi` | Normalized mutual information from quantile-binned samples | 0 to 1; measures nonlinear dependence. Finite data can give positive scores even for independent signals. |
| `psd_cosine` | Cosine similarity of Welch power spectra | 0 to 1; 1 means the same spectral shape. Ignores relative overall power. |
| `psd_js_similarity` | One minus the base-2 Jensen-Shannon distance between normalized power spectra | 0 to 1; 1 means identical relative power distribution. |
| `coherence_mean` | Mean magnitude-squared coherence across selected usable frequency bins | 0 to 1; reflects frequency-domain linear coupling. Phase-shifted signals can have high coherence despite low zero-lag correlation. |

There is no universal best metric or threshold. Start with Pearson for waveform shape, lagged correlation for possible delays, RMSE/MAE for amplitude agreement, and coherence/PSD measures for frequency behavior. These are descriptive measures, not hypothesis tests or p-values. Standard IID correlation p-values are omitted because signal samples are often autocorrelated.

PSD similarity alone does not establish synchronization: two independent signals can have similar spectra. Shared reference, filtering, common interference, or artifacts can produce high correlations/coherence. These scores do not establish causality.

## Useful examples

Analyze a selected interval and also calculate an 8-second window every 4 seconds:

```bash
python edf_similarity.py "recording.edf" --channels 0 1 2 --start 30 --stop 150 --window-sec 8 --step-sec 4 --out window_results
```

Downsample, filter, suppress a mains frequency, and discard 2 seconds at each analysis edge:

```bash
python edf_similarity.py "recording.edf" --channels 0 1 2 --sfreq 128 --highpass 1 --lowpass 40 --notch 50 --trim-sec 2 --out filtered_results
```

These filter values are examples, not defaults. Choose cutoffs for your signal and analysis. This example requires every selected native sample rate to be at least 128 Hz. The notch frequency must be below the common Nyquist frequency; harmonics must be listed explicitly if needed. When using `--lowpass 40`, frequencies above that transition are already attenuated.

Summarize spectral similarity only between 8 and 13 Hz, and search delays up to 0.25 seconds:

```bash
python edf_similarity.py "recording.edf" --channels 0 1 2 --fmin 8 --fmax 13 --max-lag-sec 0.25 --segment-sec 4 --out band_results
```

`--fmin` and `--fmax` restrict the spectral scores only. They do not band-pass the time-domain measures. Use `--highpass` and `--lowpass` as well if you want all measures to describe a filtered signal. To compare several frequency bands, run again with a new output directory for each band.

List all options:

```bash
python edf_similarity.py --help
```

## Output files

- `pairwise_similarity.csv`: one row per unordered channel pair, all scores, analysis times, units, and status. For C selected channels there are C(C-1)/2 rows.
- `channels.csv`: original labels, zero-based indices, native rates, and units. Keys include indices to distinguish duplicate labels.
- `matrices/*.csv`: one matrix per measure. Rows and columns follow the selected channel order. The diagonal is `nan` because self-pairs are not analyzed. The lag matrix changes sign across the diagonal; other matrices are symmetric.
- `similarity_heatmaps.png`: six overview matrices, with gray for undefined cells and diagonals.
- `waveform_preview.png`: first 10 seconds of the selected interval, z-scored, up to 12 channels. Plot-only point reduction may occur for dense data; all samples are used in the analysis.
- `windowed_similarity.csv`: created when `--window-sec` is specified. Times are relative to the beginning of the EDF. Incomplete final windows are omitted; overlapping windows are not independent observations.
- `metadata.json`: processing settings, package versions, timing, notes, and selected channels.

Use a new or empty output folder for every run. The script refuses to overwrite existing results. `--no-plots` creates only numerical and metadata files.

## Processing details and limits

1. Read each selected channel's calibrated physical values. EDF annotations are counted but are not automatically used for artifact exclusion. Select a clean continuous interval with `--start` and `--stop`. The file's start timestamp is not needed for within-file comparisons.
2. Align channels to the original recording time origin. Resample with polyphase low-pass filtering to the lowest selected native rate, or a lower rate specified with `--sfreq`. Upsampling is rejected. All channels share this common comparison bandwidth.
3. Apply optional zero-phase Butterworth and notch filters, then crop and trim. No filter, reference change, or artifact removal is enabled by default. Polyphase resampling still applies an anti-alias filter when reducing the rate. Zero-phase filtering uses future samples and is intended for offline analysis. Filters/resampling can introduce edge transients; choose suitable trimming for the signal and filter.
4. Compare each pair over the same sample indices. Pearson, Spearman, raw cosine, errors, and MI use simultaneous samples. Only the lagged scores search shifts. Lagged Pearson uses means and variances from the actual overlap; at least 75% overlap is retained. Ties in peak magnitude prefer the lag nearest zero. Periodic signals can have ambiguous delays.
5. Estimate spectra using a Hann window, 50% overlap, and per-segment mean removal. Default segment length is 2 seconds (minimum 8 samples). At least three complete Welch segments and two frequency bins are required; otherwise spectral measures are `nan` with a status reason. Longer segments improve frequency resolution but leave fewer averages. Three is a minimum guard, not a guarantee of precise coherence estimates. Longer recordings usually help.

Spectral DC is excluded. Coherence is averaged equally over frequency bins, excluding bins with power below `1e-12` of either channel's full-spectrum maximum. `spectral_bins` and `coherence_bins` record how many bins contribute; usable coherence bins can differ by pair. PSDs use the requested frequency band and are normalized before comparing, so total amplitude is discarded.

MI uses at most 16 quantile bins by default, reduced to `max(2, floor(sqrt(N/5)))` when that is smaller. When there are no more distinct values than bins, each distinct value is its own bin. Otherwise duplicate quantile boundaries collapse; if all quantile cuts collapse to an endpoint, a cut at the median distinct value preserves a nonconstant partition. `mi_bins_used` records the bin cap for that interval; the effective number may be lower with tied values. Normalization is `2*MI/(H(X)+H(Y))`. Do not directly interpret small score differences between windows of different lengths/bin counts as changes in dependence.

Voltage units `V`, `mV`, `uV`, `µV`, `μV`, and `nV` are converted to microvolts for RMSE/MAE. Other nonempty, exactly matching unit labels are compared in their stated units. Missing or incompatible units produce `nan` for amplitude errors. The script trusts EDF unit labels; matching units alone do not ensure channels measure the same physiological quantity. RMSE/MAE matrices can contain different units across pairs; use the pairwise table for unit-aware interpretation.

Flat or numerically near-flat signals give undefined correlation/shape/spectral measures, while amplitude errors and nonzero raw cosine can still be defined. `nan` means unavailable/undefined, not zero similarity. The CLI rejects nonfinite input values rather than deleting individual samples and breaking the time axis. The reusable `compare_pair` function instead returns a `nonfinite_samples` status.

Only continuous EDF/EDF+ is supported. Discontinuous EDF+D is rejected instead of concatenating gaps. Reading/resampling/filtering uses complete selected channels before cropping, so `--start/--stop` does not reduce file-reading time. Peak memory includes one full native channel plus retained processed channels, and computation grows with the square of channel count. Use a subset of channels for large recordings.

## Reuse from Python

```python
from edf_similarity import compare_pair

# x and y: 1-D arrays sampled at the same times, equal length, >=8 samples.
scores = compare_pair(
    x, y, fs=256,
    unit_a="uV", unit_b="uV",
    segment_sec=2, max_lag_sec=0.5,
    mi_bins=16, fmin=1, fmax=40,
)
print(scores["pearson_r"], scores["coherence_mean"])
```

`compare_pair` does not resample or filter input arrays. Align/preprocess them first, or use the EDF CLI.

## References

Validation: 21 automated checks passed on synthetic data, including a generated EDF with unequal channel rates, mixed voltage units, a known delay, independent noise, and a flat channel. Checks cover metric invariants, edge cases, filtering, CLI exports, window counts, matrix symmetry, discontinuity rejection, and overwrite protection. The generated plots were also visually inspected. Tested with Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1, PyEDFlib 0.1.42, and Matplotlib 3.11.2. Your own recording should still be inspected for artifacts and appropriate channel selection.

- [PyEDFlib reader API](https://pyedflib.readthedocs.io/en/latest/ref/edfreader.html): channel samples and physical metadata.
- [SciPy polyphase resampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html): anti-alias resampling.
- [SciPy coherence](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.coherence.html): Welch magnitude-squared coherence definition.
- [SciPy Jensen-Shannon distance](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html): normalized PSD comparison.
