"""Explicit preprocessing primitives for signed sEEG voltages.

These helpers do not read EDFs, select contacts, detect triggers, calculate
PSD, or edit results. Call line_noise_screen on calibrated, unreferenced
neuronal contacts BEFORE any line-noise removal. Exclude rejected contacts
before constructing adjacent bipolar pairs; never bridge a missing contact.

The peak-filter Q, phase mode and deviation definition are required choices.
No setting here claims to reproduce an unspecified paper's implementation.
"""
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence
import math
import re

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class LineNoiseResult:
    labels: tuple[str, ...]
    metrics: np.ndarray
    threshold: float
    pooled_median: float
    deviation_center: float
    mean_absolute_deviation: float
    retained: tuple[str, ...]
    rejected: tuple[str, ...]
    all_rejected: bool
    settings: dict


@dataclass(frozen=True)
class PreprocessedSignal:
    values: np.ndarray
    sample_rate_hz: float
    start_time_s: float
    settings: dict


def _positive(value, name):
    if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive scalar.")
    return float(value)


def _real_finite(data, ndim, name):
    data = np.asarray(data)
    if data.ndim != ndim or not data.size or np.iscomplexobj(data):
        raise ValueError(f"{name} must be a nonempty real {ndim}-D array.")
    try:
        data = data.astype(np.float64, copy=False)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc
    if not np.isfinite(data).all():
        raise ValueError(f"{name} contains nonfinite samples.")
    return data


def pooled_line_noise_threshold(absolute_samples, *, deviation_definition,
                                cutoff_multiplier=10.0, overwrite_input=False,
                                chunk_samples=1_000_000):
    """Exact pooled threshold, with chunked reductions and optional disk median.

    absolute_samples must be a one-dimensional floating-point array containing
    all absolute peak-filter samples. A writable scratch np.memmap is accepted.
    Setting overwrite_input=True permits the median selection to REORDER that
    scratch buffer in-place, avoiding a full-size median copy. Never provide
    original EDF data or any buffer whose sample ordering must be preserved.
    The arithmetic mean and mean absolute deviation use chunked float64 sums;
    no subsampling or approximate quantile is used.
    """
    samples = np.asarray(absolute_samples)
    if samples.ndim != 1 or samples.size == 0 or samples.dtype.kind != 'f':
        raise ValueError('absolute_samples must be a nonempty floating-point vector.')
    if deviation_definition not in ('mean_about_mean', 'mean_about_median'):
        raise ValueError('Choose mean_about_mean or mean_about_median explicitly.')
    if not np.isscalar(cutoff_multiplier) or not np.isfinite(cutoff_multiplier) or cutoff_multiplier < 0:
        raise ValueError('cutoff_multiplier must be finite and nonnegative.')
    if not isinstance(chunk_samples, (int, np.integer)) or chunk_samples < 1:
        raise ValueError('chunk_samples must be a positive integer.')
    if overwrite_input and not samples.flags.writeable:
        raise ValueError('In-place median needs a writable scratch array.')
    partial = []
    for first in range(0, samples.size, chunk_samples):
        block = samples[first:first+chunk_samples]
        if not np.isfinite(block).all() or np.any(block < 0):
            raise ValueError('Pooled absolute samples must be finite and nonnegative.')
        partial.append(float(np.sum(block, dtype=np.float64)))
    pooled_mean = math.fsum(partial) / samples.size
    median = float(np.median(samples, overwrite_input=overwrite_input))
    center = pooled_mean if deviation_definition == 'mean_about_mean' else median
    deviation = math.fsum(float(np.sum(np.abs(samples[first:first+chunk_samples]-center),dtype=np.float64))
                         for first in range(0,samples.size,chunk_samples)) / samples.size
    return {'threshold': median+float(cutoff_multiplier)*deviation,
            'pooled_median': median, 'pooled_mean': pooled_mean,
            'deviation_center': center, 'mean_absolute_deviation': deviation,
            'sample_count': int(samples.size)}


def line_noise_screen(
    values,
    labels: Sequence[str],
    fs,
    *,
    q,
    peak_mode,
    deviation_definition,
    cutoff_multiplier=10.0,
    mains_hz=50.0,
    max_working_bytes=512 * 1024**2,
):
    """Screen channel-by-sample voltages using pooled absolute peak output.

    Metric per channel: mean(abs(peak_filtered_voltage)). The cutoff is
    median(pooled_abs_output) + cutoff_multiplier * mean_absolute_deviation.
    Both metric and cutoff have the INPUT VOLTAGE UNITS, not squared units.

    deviation_definition is exactly 'mean_about_mean' or 'mean_about_median'.
    Both use a MEAN of absolute deviations, never median absolute deviation.
    peak_mode='causal' uses one pass; 'zero_phase' uses forward/reverse
    filtering and therefore a squared magnitude response. No samples are
    trimmed, detrended, rectified in the retained original signal, or clipped.

    This exact in-memory implementation raises on an excessive working-set
    estimate. It does not sample the pooled distribution or approximate its
    median. For long EDF recordings, use an explicitly designed disk-backed
    caller instead of increasing this limit blindly.
    """
    x = _real_finite(values, 2, 'values')
    fs, q, mains_hz = (_positive(v, n) for v, n in
                       [(fs, 'fs'), (q, 'q'), (mains_hz, 'mains_hz')])
    if mains_hz >= fs / 2:
        raise ValueError('The line frequency must be strictly below Nyquist.')
    if not np.isscalar(cutoff_multiplier) or not np.isfinite(cutoff_multiplier) or cutoff_multiplier < 0:
        raise ValueError('cutoff_multiplier must be finite and nonnegative.')
    if peak_mode not in ('causal', 'zero_phase'):
        raise ValueError("peak_mode must be 'causal' or 'zero_phase'.")
    if deviation_definition not in ('mean_about_mean', 'mean_about_median'):
        raise ValueError('Choose mean_about_mean or mean_about_median explicitly.')
    names = tuple(labels)
    if len(names) != x.shape[0] or any(not isinstance(s, str) or not s.strip() for s in names):
        raise ValueError('Supply one nonempty string label per channel.')
    if len({s.casefold() for s in names}) != len(names):
        raise ValueError('Channel labels must be unique.')
    auxiliary = r"(?:DC\d+|TRIG(?:GER)?|ECG|EKG|EOG|EMG|OSAT|PR|PLETH|EDF ANNOTATIONS)"
    if any(re.fullmatch(auxiliary, s.strip(), re.I) for s in names):
        raise ValueError('Screen only selected neuronal contacts; remove trigger/auxiliary channels.')
    _positive(max_working_bytes, 'max_working_bytes')
    # Conservative allowance for filtered values and median/deviation temporaries.
    estimate = x.size * np.dtype(np.float64).itemsize * 6
    if estimate > max_working_bytes:
        raise MemoryError(f'Exact screening estimates {estimate} bytes; limit is {max_working_bytes}.')
    b, a = signal.iirpeak(mains_hz, q, fs=fs)
    if peak_mode == 'zero_phase':
        filtered = signal.filtfilt(b, a, x, axis=-1)
    else:
        filtered = signal.lfilter(b, a, x, axis=-1)
    absolute = np.abs(filtered)
    metrics = absolute.mean(axis=1)
    pooled = pooled_line_noise_threshold(absolute.reshape(-1),
        deviation_definition=deviation_definition, cutoff_multiplier=cutoff_multiplier)
    pooled_median, center, deviation, threshold = (pooled[k] for k in
        ['pooled_median','deviation_center','mean_absolute_deviation','threshold'])
    reject = metrics > threshold
    settings = {
        'mains_hz': mains_hz, 'q': q, 'bandwidth_hz': mains_hz/q,
        'peak_mode': peak_mode, 'deviation_definition': deviation_definition,
        'cutoff_multiplier': float(cutoff_multiplier), 'sampling_rate_hz': fs,
        'metric': 'mean absolute peak-filter output, in input voltage units',
        'pool': 'all absolute filtered samples from supplied contacts',
        'b': b.tolist(), 'a': a.tolist(), 'samples_per_channel': x.shape[1],
    }
    return LineNoiseResult(names, metrics, threshold, pooled_median, center, deviation,
                           tuple(s for s, bad in zip(names, reject) if not bad),
                           tuple(s for s, bad in zip(names, reject) if bad),
                           bool(reject.all()), settings)


def preprocess_signal(
    values,
    fs,
    *,
    target_fs,
    low_hz,
    high_hz,
    filter_order,
    notch_q,
    analysis_bands,
    mains_hz=50.0,
    start_time_s=0.0,
):
    """Resample a signed continuous bipolar voltage, then filter zero-phase.

    target_fs=None keeps the native rate; upsampling is rejected. The original
    timestamp of sample zero is retained, and sample i occurs at
    start_time_s + i / sample_rate_hz. Detect triggers separately on native DC.

    Resampling uses scipy.signal.resample_poly's anti-aliasing FIR. Then a
    Butterworth SOS bandpass (or highpass if high_hz=None) and second-order
    IIR notches at all positive mains harmonics strictly below Nyquist are
    applied forward/reverse. A requested analysis band outside the configured
    passband or Nyquist is rejected, never silently truncated. Filter cutoffs
    are not flat-passband guarantees: forward/reverse filtering squares the
    magnitude response, and notches deliberately attenuate analysis bins near
    harmonics. Retain this information in PSD/normalization metadata.
    """
    x = _real_finite(values, 1, 'values')
    fs = _positive(fs, 'fs')
    out_fs = fs if target_fs is None else _positive(target_fs, 'target_fs')
    if out_fs > fs:
        raise ValueError('Upsampling cannot restore missing frequencies; choose target_fs <= fs.')
    low_hz, notch_q, mains_hz = (_positive(v,n) for v,n in
                                [(low_hz,'low_hz'),(notch_q,'notch_q'),(mains_hz,'mains_hz')])
    if not isinstance(filter_order, (int, np.integer)) or isinstance(filter_order, bool) or filter_order < 1:
        raise ValueError('filter_order must be a positive integer.')
    if not np.isscalar(start_time_s) or not np.isfinite(start_time_s):
        raise ValueError('start_time_s must be finite.')
    nyquist = out_fs / 2
    if low_hz >= nyquist or mains_hz >= nyquist:
        raise ValueError('High-pass and mains frequencies must be strictly below output Nyquist.')
    if high_hz is not None:
        high_hz = _positive(high_hz, 'high_hz')
        if not low_hz < high_hz < nyquist:
            raise ValueError('Require 0 < low_hz < high_hz < output Nyquist.')
    bands = _real_finite(analysis_bands, 2, 'analysis_bands')
    if bands.shape[1] != 2 or np.any(bands[:,0] >= bands[:,1]):
        raise ValueError('analysis_bands must contain increasing [low, high] rows.')
    if np.any(bands[:,0] < low_hz) or np.any(bands[:,1] > nyquist):
        raise ValueError('Analysis frequencies fall outside the high-pass/output Nyquist limits.')
    if high_hz is not None and np.any(bands[:,1] > high_hz):
        raise ValueError('The configured low-pass cutoff would remove requested analysis frequencies.')
    ratio = Fraction(str(out_fs)) / Fraction(str(fs))
    if max(ratio.numerator, ratio.denominator) > 10000:
        raise ValueError('Sampling-rate ratio is impractically large; specify an exact practical rate.')
    resampled = ratio.numerator != ratio.denominator
    # A downsampled endpoint at Nyquist lies in the anti-alias transition.
    if resampled and np.any(bands[:,1] >= nyquist):
        raise ValueError('Leave an anti-alias transition margin above the analyzed band when downsampling.')
    if resampled:
        x = signal.resample_poly(x, ratio.numerator, ratio.denominator,
                                 window=('kaiser', 5.0), padtype='constant')
    else:
        x = x.copy()
    if high_hz is None:
        sos = signal.butter(filter_order, low_hz, btype='highpass', fs=out_fs, output='sos')
    else:
        sos = signal.butter(filter_order, [low_hz,high_hz], btype='bandpass', fs=out_fs, output='sos')
    x = signal.sosfiltfilt(sos, x)
    harmonics = []
    harmonic = mains_hz
    while harmonic < nyquist:
        harmonics.append(harmonic)
        harmonic = mains_hz * (len(harmonics)+1)
    notch_sos = np.vstack([signal.tf2sos(*signal.iirnotch(f, notch_q, fs=out_fs)) for f in harmonics])
    x = signal.sosfiltfilt(notch_sos, x)
    if not np.isfinite(x).all():
        raise ValueError('Preprocessing produced nonfinite values.')
    settings = {
        'input_rate_hz': fs, 'output_rate_hz': out_fs,
        'resample_up': ratio.numerator, 'resample_down': ratio.denominator,
        'resample_filter': 'polyphase anti-alias FIR, Kaiser beta=5.0' if resampled else 'none',
        'resample_padtype': 'constant' if resampled else None,
        'low_hz': low_hz, 'high_hz': high_hz, 'butterworth_prototype_order': int(filter_order),
        'phase': 'forward/reverse zero phase', 'notch_hz': harmonics, 'notch_q': notch_q,
        'notch_bandwidths_hz': [f/notch_q for f in harmonics],
        'analysis_bands_hz': bands.tolist(), 'start_time_s': float(start_time_s),
        'nyquist_hz': nyquist, 'native_nyquist_included': bool(np.any(bands[:,1] == nyquist)),
        'rectified': False, 'trigger_processing': 'none; detect on native DC independently',
    }
    return PreprocessedSignal(x, out_fs, float(start_time_s), settings)
