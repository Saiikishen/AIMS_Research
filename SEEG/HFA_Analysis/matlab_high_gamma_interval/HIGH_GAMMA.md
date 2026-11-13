# Trigger-locked bipolar sEEG high-gamma PSD

This MATLAB workflow reads an EDF recording, forms adjacent bipolar depth-electrode pairs, and calculates the 80–150 Hz power spectral density (PSD) in the 500 ms before and 500 ms after each trigger onset. It exports an Excel workbook with the peak PSD and its frequency for every pair and trigger.

## Run the analysis

Requires **MATLAB R2020b or newer and Signal Processing Toolbox**. Microsoft Excel and DSP System Toolbox are not required.

1. Open `run_high_gamma_analysis.m` in MATLAB.
2. Review the trigger and electrode settings near the top of the script.
3. Click **Run** and select the `.edf` file.
4. Open the resulting workbook and select **PeaksByTrigger**.

By default, a timestamped `.xlsx` workbook and matching `.mat` file are created beside the EDF. Set `EDF_PATH` and `OUTPUT_XLSX` in the runner to use fixed paths. The output directory must already exist, and existing output files are not overwritten.

To call the function directly, make `SEEG` your MATLAB current folder or add it to the MATLAB path:

```matlab
options = struct();
options.TriggerChannel = "TRIGGER";
options.TriggerPolarity = "positive";
options.MinPulseWidthSeconds = 0.002;
options.MinTriggerIntervalSeconds = 0.05;

results = seeg_high_gamma_psd( ...
    "C:\data\recording.edf", ...
    "C:\data\recording_high_gamma.xlsx", options);
```

Calling `seeg_high_gamma_psd()` opens the EDF chooser and uses the function defaults. The function defaults accept pulses at least **1 ms** wide and onset separations of at least **10 ms**; the runner uses **2 ms** and **50 ms**, respectively.

## Select an analysis interval

Edit these settings in `run_high_gamma_analysis.m` to analyze, for example,
only **200 to 400 seconds** from the EDF recording start:

```matlab
options.AnalysisStartSeconds = 200;
options.AnalysisEndSeconds = 400;
```

Only triggers with **both complete 500 ms windows inside [200, 400) seconds**
are analyzed. For this example the aligned onset must be between 200.5 and
399.5 seconds, inclusive. The pre/post window lengths remain 500 ms. End
times must not exceed the recording duration; `Inf` means the recording end.
Use `0` and `Inf` to retain the original full-recording behavior.

All exported timestamps remain relative to the EDF start. Excel trigger
columns restart at 1 for the selected triggers. `OriginalTriggerIndex` in
**Triggers** and **NumericResults** identifies each pulse's number in the full
recording. **Settings** records the effective interval and excluded pulse count.
An interval without any complete trigger windows produces a clear error.

The full continuous signals are still used for notch filtering and DC pulse
detection, so selecting an interval does not introduce filter startup artifacts
at its boundaries. PSD calculation and export are limited to retained triggers.

## Trigger and electrode settings

The inspected acquisition labels the requested DC1 signal **TRIGGER**. It contains **94 positive-going pulses**, sampled at **2048 Hz**. The runner therefore selects `TRIGGER`. The function accepts `DC1` and `TRIGGER` as fallback aliases when the requested label is absent; it does not substitute the separate `TRIG` signal.

Automatic detection uses an onset threshold halfway between the median baseline and the maximum excursion, with a lower reset threshold to prevent repeated detections within a pulse. For negative pulses, set `TriggerPolarity = "negative"`. Inspect the **Triggers** and **Settings** sheets to confirm the detected count, times, pulse widths, polarity, and thresholds. If needed, set `TriggerThreshold` and `TriggerResetThreshold` explicitly in the trigger channel's native EDF physical units. Automatic thresholds assume that the channel is idle for most of the recording. A pulse already active at the recording start is ignored because its onset is unknown.

The default shaft selection includes all named depth-electrode groups identified in the supplied acquisition:

```matlab
options.ShaftNames = ["TP","FP","aX","pX","Y","AF","MF","SMA", ...
    "A","B","P","dPO","Lp","La","Lv","I"];
```

Pairing follows contact numbers within each shaft: **A1−A2, A2−A3, …**. Bipolar subtraction is applied to the voltage signals before PSD calculation. Zero-padded names, `EEG`/`SEEG` prefixes, and a `Ref` suffix are supported. Missing or excluded contacts are never bridged; for example, missing **FP5** removes FP4−FP5 and FP5−FP6 without creating FP4−FP6. The final contact on a shaft is included as the reference for its preceding pair.

Automatic selection distinguishes contiguous depth labels such as `P3` from spaced scalp labels such as `P 3` and `P 4`; spaced shaft/contact names are accepted only when explicitly selected through `ElectrodeLabels`. Underscore and hyphen separators remain supported.

For another implantation, change `ShaftNames`. To select contacts explicitly, set `ElectrodeLabels` to exact EDF labels; this overrides the shaft list. Use `ExcludeLabels` for known bad contacts. An empty `ShaftNames` enables generic numbered-contact detection, which cannot reliably distinguish depth electrodes from numbered scalp channels. Review the **Channels** sheet for included, excluded, unpaired, and unrecognized channels.

## What is calculated

1. **Calibration and bipolar reference:** Apply the EDF's physical calibration, including any reversed physical gain, convert voltage units to µV, and subtract consecutive contacts on each selected shaft. A trigger signal can have a different sample rate from the electrodes. The two contacts in a bipolar pair must have matching rates greater than 300 Hz.
2. **50 Hz notch:** Filter each complete continuous bipolar signal with a 49–51 Hz Butterworth bandstop filter, using a second-order prototype and second-order sections with `filtfilt`. The bandstop has order four before forward/reverse filtering; `filtfilt` produces zero phase and a squared magnitude response. Filtering occurs before extraction of the epochs.
3. **Epochs:** Use **[−0.500, 0) s** before onset and **[0, +0.500) s** after onset. The first post-trigger sample is the first electrode sample at or after the detected onset. The two windows do not share samples. Alignment times and any sub-sample offset are recorded in **NumericResults**.
4. **PSD:** Remove each epoch's mean, apply a periodic Hann window, and calculate a one-sided periodogram using the entire 500 ms epoch. There is no zero padding. Frequency-bin spacing is **2 Hz**; Hann smoothing is broader than that spacing. The electrode sample rate must permit an exact 500 ms sample count.
5. **Peak:** Select the highest PSD ordinate within the inclusive **80–150 Hz** range, separately for the before and after windows. The exported “amplitude” is **peak PSD in µV²/Hz**, not sinusoidal voltage amplitude or RMS amplitude. A cell such as `16.7 uV^2/Hz at 90 Hz` contains both requested values.

The numeric sheets also include band power, obtained by trapezoidal integration of the 80–150 Hz PSD in µV², and `10*log10(after/before)` band-power change in dB. This change is left undefined when either band power is zero.

## Workbook and MATLAB outputs

**PeaksByTrigger** is the main sheet, with one row per bipolar pair:

| Electrode pair | Before trigger 1 | After trigger 1 | Before trigger 2 | After trigger 2 | … |
| --- | --- | --- | --- | --- | --- |
| A1-A2 | Peak PSD at frequency | Peak PSD at frequency | Peak PSD at frequency | Peak PSD at frequency | … |

The other sheets provide:

| Sheet | Contents |
| --- | --- |
| **Summary** | One before/after peak result per pair, obtained from the mean PSD spectra across complete trigger epochs. |
| **NumericResults** | Separate numeric PSD, frequency, band-power, and change columns for every pair/trigger; onset and alignment times, exact window boundaries, and status flags. |
| **SummaryNumeric** | Numeric summary values and the number of valid trigger epochs per pair. |
| **Triggers** | Detected onset, duration, and whether a pulse is truncated at the recording end. |
| **Channels** | EDF labels, canonical contacts, shaft/contact numbers, units, sampling rates, and inclusion roles. |
| **Settings** | Source and analysis settings, actual trigger thresholds, rejected-pulse counts, and method details. |

Summary peaks are the **peaks of the arithmetic mean PSD curves in linear power**. They are not averages of the individual peak frequencies or individual peak PSD values.

The `.mat` file stores `result`, including the same numeric tables and every before/after 80–150 Hz PSD curve in `result.Spectra`. Each spectrum matrix has frequency bins in rows and triggers in columns. Set `SaveMat = false` to disable the sidecar file.

## Interpretation and incomplete data

In full-recording mode, a trigger without both complete 500 ms windows is retained with `incomplete_window` status. Both results for that pair/trigger are left uncalculated and excluded from the summary. When an analysis interval is specified, such triggers are excluded from the exported trigger set instead. `NearRecordingEdge` flags complete epochs within two seconds of a recording boundary, where filter transients may remain. `OtherTriggerWithinWindow` identifies nearby trigger onsets, including pulses outside the selected interval; these epochs are retained. Discontinuous EDF+ (`EDF+D`) recordings are rejected so that recording gaps are not silently joined.

Only the **50 Hz** region is notched. Mains harmonics near **100 and 150 Hz** remain inside the search band and may produce the largest peak. The workflow does not automatically reject movement, stimulation, epileptiform, or other artifacts. Zero-phase filtering can spread transients across trigger onset. Inspect the recording and exclude known bad contacts before interpreting the results.

The workbook provides descriptive spectral changes. It does **not** perform a statistical test for high-gamma activation, and a larger peak alone is not an activation criterion.

## Synthetic validation

The package includes synthetic EDF tests for peak recovery, unit conversion, bipolar cancellation, timing, polarity, missing contacts, boundary handling, summary averaging, and Excel export. Interval tests additionally check exact boundary inclusion, original trigger numbers, mixed-rate alignment, invalid/empty intervals, and equality with full-recording PSD values. From the folder containing the MATLAB scripts, run:

```matlab
testResults = runtests('tests');
assertSuccess(testResults);
```

## Fixed-baseline per-frequency normalization

`run_subject2_normalized_analysis.m` reruns Subject 2 using the **258–420 s**
trigger interval, **245–255 s** fixed baseline, and **1700–1710 s** experiment
comparison. The normalized bands are **50–150 Hz** and **150–256 Hz**.

For each bipolar pair, the baseline interval is split into twenty consecutive,
nonoverlapping 500 ms windows. Each window has the same mean removal, periodic
Hann periodogram, 2 Hz frequency grid, and continuous 50 Hz notch as a trigger
window. The arithmetic mean baseline PSD is calculated independently at each
frequency, then every observation is divided by that fixed baseline:

```text
B(f) = mean of the twenty baseline PSD values at frequency f
R(f, window) = PSD(f, window) / B(f)
```

These are dimensionless power ratios: **1** means baseline power, **2** means
twice baseline, and **0.5** means half baseline. Frequencies are normalized
before averaging across a band or across windows. The normalized experiment
comparison also uses twenty nonoverlapping 500 ms windows and exactly the same
`B(f)`, so every normalized result has a common estimator and denominator.
This normalized experiment method differs from the earlier raw full-10-second
periodogram results; those earlier values should be retained separately.

Summary peaks are peaks of the mean normalized spectrum, not means of trial
peaks. Before/after percentage change is
`100*(AfterMeanRatio-BeforeMeanRatio)/BeforeMeanRatio`. It is undefined if the
before mean is zero. No significance test or automatic artifact rejection is
introduced. Normalization adjusts frequency-dependent baseline power; it does
not remove line noise or guarantee that every 1/f-related effect is absent.

The baseline must be fully recorded and contain a whole number of 500 ms
windows. Experiment intervals must contain equal sample counts. Nonpositive or
nonfinite baseline bins are marked `NaN`, with valid and total bin counts in
the normalized tables; no small-value floor or clipping is applied. The
inclusive Nyquist bin at 256 Hz is retained without doubling at a sample rate
of 512 Hz. The shared 150 Hz bin is included in both requested bands.

Additional options are:

```matlab
options.FrequencyBand = [50 256];       % Raw PSD retention and peak range.
options.NormalizationBands = [50 150; 150 256];
options.BaselineIntervalSeconds = [245 255];
options.ExperimentAfterIntervalSeconds = [1700 1710];
options.WriteWorkbook = false;          % Return results without Excel output.
options.SaveMat = false;                % Also disable MAT-file writing.
```

The original defaults remain an unnormalized 80–150 Hz analysis. When
normalization is enabled, the return value additionally contains
`NormalizedPerTrigger`, `NormalizedSummary`, and `NormalizedSpectra`. The
spectra retain raw PSD, the frequency-specific baseline, ratios, and individual
experiment-window spectra. With workbook writing enabled, the two normalized
tables are exported in dedicated sheets. Existing output files are never
overwritten. The configured Subject 2 runner creates a new timestamped output,
while the current analysis can be added to an existing workbook separately.

Run the normalization tests with:

```matlab
assertSuccess(runtests('tests_normalization.m'));
```

## References

- [MathWorks: EDF reading and record/sample timing](https://www.mathworks.com/help/signal/ref/edfread.html)
- [MathWorks: periodogram PSD estimation and units](https://www.mathworks.com/help/signal/ref/periodogram.html)
- [MathWorks: forward/reverse zero-phase filtering](https://www.mathworks.com/help/signal/ref/filtfilt.html)
