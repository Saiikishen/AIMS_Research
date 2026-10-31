#!/usr/bin/env python3
"""Compare every selected pair of channels in a continuous EDF/EDF+ file.

Install: python -m pip install -r requirements.txt
Inspect: python edf_similarity.py recording.edf --list-channels
Run:     python edf_similarity.py recording.edf --channels 0 1 2 --out results

Measures describe different properties; they are not significance tests.
See README.md for interpretation, defaults, assumptions, and examples.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from fractions import Fraction
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np
import pyedflib
from scipy import signal, stats
from scipy.special import rel_entr


METRICS = [
    "pearson_r", "spearman_r", "cosine_similarity", "rmse", "mae", "z_rmse",
    "lag_peak_r", "lag_peak_abs_r", "lag_seconds", "nmi", "psd_cosine",
    "psd_js_similarity", "coherence_mean",
]
SKIP_LABELS = {"status", "trigger", "triggers", "annotation", "annotations",
               "edf annotations", "bdf annotations"}


def canonical_unit(unit: str) -> tuple[str, float]:
    """Convert recognized voltage units to uV; preserve other unit labels."""
    unit = unit.strip().replace("µ", "u").replace("μ", "u")
    factors = {"V": 1e6, "mV": 1e3, "uV": 1.0, "nV": 1e-3}
    return ("uV", factors[unit]) if unit in factors else (unit, 1.0)


def standardize(x: np.ndarray) -> np.ndarray | None:
    centered = x - np.mean(x)
    sd = np.sqrt(np.mean(centered ** 2))
    tolerance = 8 * np.finfo(float).eps * np.max(np.abs(x))
    if sd <= tolerance or not np.isfinite(sd):
        return None
    return centered / sd


def normalized_mi(x: np.ndarray, y: np.ndarray, bins: int) -> float:
    """Quantile-bin estimate of 2 I(X;Y)/(H(X)+H(Y)); finite-sample biased."""
    def discretize(values):
        support, inverse = np.unique(values, return_inverse=True)
        if len(support) <= bins:
            return inverse
        cuts = np.unique(np.quantile(values, np.arange(1, bins) / bins))
        cuts = cuts[(cuts > support[0]) & (cuts < support[-1])]
        if len(cuts) == 0:
            # An overwhelmingly common endpoint can collapse all quantiles.
            # An interior cut retains at least the distinction from rare values.
            cuts = np.array([support[len(support) // 2]])
        return np.searchsorted(cuts, values, side="right")

    a, b = discretize(x), discretize(y)
    counts = np.zeros((int(a.max()) + 1, int(b.max()) + 1), dtype=float)
    np.add.at(counts, (a, b), 1)
    joint = counts / counts.sum()
    px, py = joint.sum(axis=1), joint.sum(axis=0)
    independent = px[:, None] * py[None, :]
    occupied = joint > 0
    mi = np.sum(joint[occupied] * np.log(joint[occupied] / independent[occupied]))
    entropy_sum = stats.entropy(px) + stats.entropy(py)
    return float(np.clip(2 * mi / entropy_sum, 0, 1)) if entropy_sum > 0 else np.nan


def peak_lag_correlation(x: np.ndarray, y: np.ndarray, fs: float,
                         max_lag_sec: float) -> tuple[float, float]:
    """Overlap-normalized Pearson r. Positive delay means y follows x.

    x and y should already be standardized. Each lag is re-centered and
    re-normalized on its actual overlapping samples using prefix sums.
    At least 75% of the original samples must overlap.
    """
    n = len(x)
    limit = min(int(round(max_lag_sec * fs)), n // 4)
    lags = np.arange(-limit, limit + 1)
    start_a, end_a = np.maximum(0, -lags), n - np.maximum(0, lags)
    start_b, end_b = np.maximum(0, lags), n - np.maximum(0, -lags)
    count = n - np.abs(lags)

    def sums(values, start, end):
        prefix = np.concatenate(([0.0], np.cumsum(values)))
        return prefix[end] - prefix[start]

    sa, sb = sums(x, start_a, end_a), sums(y, start_b, end_b)
    va = sums(x * x, start_a, end_a) - sa * sa / count
    vb = sums(y * y, start_b, end_b) - sb * sb / count
    products = signal.correlate(y, x, mode="full", method="fft")[n - 1 + lags]
    denominator = np.sqrt(np.maximum(va, 0) * np.maximum(vb, 0))
    correlations = np.full(len(lags), np.nan)
    usable = denominator > np.finfo(float).eps * count
    correlations[usable] = (products[usable] - sa[usable] * sb[usable] / count[usable]) / denominator[usable]
    correlations = np.clip(correlations, -1, 1)
    if not np.any(np.isfinite(correlations)):
        return np.nan, np.nan
    best = np.nanmax(np.abs(correlations))
    ties = np.flatnonzero(np.isclose(np.abs(correlations), best, rtol=0, atol=1e-10))
    index = ties[np.argmin(np.abs(lags[ties]))]
    return float(correlations[index]), float(lags[index] / fs)


def spectral_metrics(x, y, fs, segment_sec, fmin, fmax):
    """Welch spectra and coherence, requiring at least three segments."""
    out = {"psd_cosine": np.nan, "psd_js_similarity": np.nan,
           "coherence_mean": np.nan}
    nperseg = max(8, int(round(segment_sec * fs)))
    overlap = nperseg // 2
    segments = 0 if len(x) < nperseg else 1 + (len(x) - nperseg) // (nperseg - overlap)
    out.update(welch_segments=segments, spectral_segment_samples=nperseg,
               spectral_bins=0)
    if segments < 3:
        return out, "fewer_than_3_welch_segments"
    kwargs = dict(fs=fs, window="hann", nperseg=nperseg,
                  noverlap=overlap, detrend="constant", scaling="density")
    frequencies, pxx = signal.welch(x, **kwargs)
    _, pyy = signal.welch(y, **kwargs)
    _, pxy = signal.csd(x, y, **kwargs)
    # DC is excluded: the PSDs describe fluctuations, not mean offsets.
    selected = (frequencies > 0) & (frequencies >= fmin) & (frequencies <= fmax)
    out["spectral_bins"] = int(selected.sum())
    if selected.sum() < 2:
        return out, "fewer_than_2_frequency_bins"
    a, b = pxx[selected], pyy[selected]
    if a.sum() <= 0 or b.sum() <= 0:
        return out, "zero_power_in_frequency_band"
    a_norm, b_norm = a / a.sum(), b / b.sum()
    out["psd_cosine"] = float(np.clip(np.dot(a_norm, b_norm) /
        (np.linalg.norm(a_norm) * np.linalg.norm(b_norm)), 0, 1))
    # JS distance is sqrt(divergence); clamp tiny negative rounding errors.
    midpoint = 0.5 * (a_norm + b_norm)
    divergence = 0.5 * (rel_entr(a_norm, midpoint).sum() + rel_entr(b_norm, midpoint).sum()) / np.log(2)
    distance = np.sqrt(np.clip(divergence, 0, 1))
    out["psd_js_similarity"] = float(np.clip(1 - distance, 0, 1))
    # Exclude numerical zero-power bins where division would be unstable.
    usable = (a > pxx.max() * 1e-12) & (b > pyy.max() * 1e-12)
    out["coherence_bins"] = int(usable.sum())
    if not usable.any():
        return out, "no_usable_coherence_bins"
    coherence = np.abs(pxy[selected][usable]) ** 2 / (a[usable] * b[usable])
    out["coherence_mean"] = float(np.mean(np.clip(coherence, 0, 1)))
    return out, ""


def compare_pair(x, y, fs, unit_a="uV", unit_b="uV", segment_sec=2.0,
                 max_lag_sec=0.5, mi_bins=16, fmin=0.0, fmax=None):
    """Compare equal-length, aligned arrays; returned values are Python scalars.

    Input arrays use the units given in unit_a/unit_b. Recognized voltage
    scales are converted for amplitude errors. No individual samples are
    dropped, interpolated, or shifted for the zero-lag measures.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) < 8:
        raise ValueError("Signals must be 1-D, equal length, and have at least 8 samples.")
    fmax = fs / 2 if fmax is None else fmax
    numeric = [fs, segment_sec, max_lag_sec, fmin, fmax]
    if not all(np.isfinite(numeric)) or fs <= 0 or segment_sec <= 0 or max_lag_sec < 0:
        raise ValueError("Sampling rate/segment length must be positive; lag must be nonnegative.")
    if not 0 <= fmin < fmax <= fs / 2:
        raise ValueError("Require 0 <= fmin < fmax <= sampling rate / 2.")
    if not isinstance(mi_bins, (int, np.integer)) or not 2 <= mi_bins <= 256:
        raise ValueError("mi_bins must be an integer from 2 to 256.")
    result = {key: np.nan for key in METRICS}
    result.update(n_samples=len(x), amplitude_unit="", welch_segments=0,
                  spectral_segment_samples=max(8, int(round(segment_sec * fs))),
                  spectral_bins=0, coherence_bins=0,
                  lag_search_seconds=min(int(round(max_lag_sec * fs)), len(x) // 4) / fs,
                  mi_bins_used=min(mi_bins, max(2, int(np.sqrt(len(x) / 5)))), status="ok")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        result["status"] = "nonfinite_samples"
        return result

    notes = []
    canonical_a, factor_a = canonical_unit(unit_a)
    canonical_b, factor_b = canonical_unit(unit_b)
    if canonical_a and canonical_a == canonical_b:
        difference = x * factor_a - y * factor_b
        result["rmse"] = float(np.sqrt(np.mean(difference ** 2)))
        result["mae"] = float(np.mean(np.abs(difference)))
        result["amplitude_unit"] = canonical_a
    else:
        notes.append("incompatible_or_unknown_amplitude_units")
    # Raw cosine retains the DC offset, unlike Pearson correlation.
    scale_x, scale_y = np.max(np.abs(x)), np.max(np.abs(y))
    if scale_x > 0 and scale_y > 0:
        a, b = x / scale_x, y / scale_y
        result["cosine_similarity"] = float(np.clip(
            np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))
    zx, zy = standardize(x), standardize(y)
    if zx is None or zy is None:
        notes.append("constant_or_near_constant_signal")
    else:
        result["pearson_r"] = float(np.clip(np.mean(zx * zy), -1, 1))
        result["spearman_r"] = float(stats.spearmanr(x, y).statistic)
        result["z_rmse"] = float(np.sqrt(np.mean((zx - zy) ** 2)))
        peak, lag = peak_lag_correlation(zx, zy, fs, max_lag_sec)
        result.update(lag_peak_r=peak, lag_peak_abs_r=abs(peak), lag_seconds=lag)
        result["nmi"] = normalized_mi(x, y, result["mi_bins_used"])
        spectrum, note = spectral_metrics(zx, zy, fs, segment_sec, fmin, fmax)
        result.update(spectrum)
        if note:
            notes.append(note)
    result["status"] = ";".join(notes) if notes else "ok"
    return result


def channel_headers(reader):
    counts = reader.getNSamples()
    duration = float(reader.getFileDuration())
    return [dict(index=i, name=reader.getLabel(i).strip(),
                 original_unit=reader.getPhysicalDimension(i).strip(),
                 native_sfreq=float(counts[i] / duration), samples=int(counts[i]))
            for i in range(reader.signals_in_file)]


def load_edf(path: Path, indices, target_fs, start, stop, highpass, lowpass, notch,
             trim_sec):
    # EDF+D contains discontinuous data records. Concatenating them is invalid.
    with path.open("rb") as handle:
        handle.seek(192)
        reserved = handle.read(44)
    if reserved.startswith((b"EDF+D", b"BDF+D")):
        raise ValueError("Discontinuous EDF+D/BDF+D is unsupported. Export a continuous interval first.")

    notes = []
    with pyedflib.EdfReader(str(path)) as reader:
        headers = channel_headers(reader)
        if indices is None:
            indices = [h["index"] for h in headers if h["name"].lower() not in SKIP_LABELS]
        if len(indices) < 2 or len(set(indices)) != len(indices):
            raise ValueError("Select at least two distinct channel indices.")
        if any(i < 0 or i >= len(headers) for i in indices):
            raise ValueError("Channel index out of range; use --list-channels.")
        chosen = [headers[i].copy() for i in indices]
        native_min = min(h["native_sfreq"] for h in chosen)
        fs = native_min if target_fs is None else target_fs
        if not np.isfinite(fs) or fs <= 0 or fs > native_min * (1 + 1e-12):
            raise ValueError(f"--sfreq must be > 0 and <= {native_min:g} Hz (lowest selected rate).")
        if len({h["native_sfreq"] for h in chosen}) > 1:
            notes.append(f"Mixed sampling rates: all selected channels resampled to {fs:g} Hz. "
                         "Select only relevant channels to avoid an unwanted bandwidth reduction.")
        duration = min(h["samples"] / h["native_sfreq"] for h in chosen)
        stop = duration if stop is None else stop
        if not 0 <= start < stop <= duration + 1e-9:
            raise ValueError(f"Require 0 <= start < stop <= {duration:g} seconds.")
        if highpass is not None and not 0 < highpass < fs / 2:
            raise ValueError("--highpass must be between 0 and Nyquist.")
        if lowpass is not None and not 0 < lowpass < fs / 2:
            raise ValueError("--lowpass must be between 0 and Nyquist.")
        if highpass is not None and lowpass is not None and highpass >= lowpass:
            raise ValueError("--highpass must be below --lowpass.")
        if any(not 0 < value < fs / 2 for value in notch):
            raise ValueError("Each --notch frequency must be between 0 and Nyquist.")
        annotation_count = len(reader.readAnnotations()[0])
        if annotation_count:
            notes.append(f"EDF contains {annotation_count} annotations. They are not automatically "
                         "excluded; select an artifact-free continuous interval with --start/--stop.")
        processed = []
        # Resample/filter from the original common time origin, THEN crop.
        # Read one original channel at a time to reduce peak memory usage.
        for h in chosen:
            values = reader.readSignal(h["index"]).astype(float, copy=False)
            if not np.isfinite(values).all():
                raise ValueError(f"Channel {h['index']} ({h['name']}) contains nonfinite samples.")
            ratio = Fraction(str(fs)) / Fraction(str(h["native_sfreq"]))
            ratio = ratio.limit_denominator(100000)
            actual_fs = h["native_sfreq"] * ratio.numerator / ratio.denominator
            if abs(actual_fs / fs - 1) * duration * fs > 0.01:
                raise ValueError("Sampling-rate ratio cannot be represented accurately enough.")
            if max(ratio.numerator, ratio.denominator) > 100000:
                raise ValueError("Sampling-rate ratio is too large for practical resampling.")
            if ratio.numerator != ratio.denominator:
                values = signal.resample_poly(values, ratio.numerator, ratio.denominator, padtype="line")
            if highpass is not None or lowpass is not None:
                cutoff = [highpass, lowpass] if highpass is not None and lowpass is not None else (
                    highpass if highpass is not None else lowpass)
                kind = "bandpass" if highpass is not None and lowpass is not None else (
                    "highpass" if highpass is not None else "lowpass")
                sos = signal.butter(4, cutoff, btype=kind, fs=fs, output="sos")
                values = signal.sosfiltfilt(sos, values)
            for frequency in notch:
                b, a = signal.iirnotch(frequency, Q=30, fs=fs)
                values = signal.filtfilt(b, a, values)
            first = int(math.ceil((start + trim_sec) * fs - 1e-9))
            last = int(math.ceil((stop - trim_sec) * fs - 1e-9))
            if last - first < 8:
                raise ValueError("Selected interval after trimming must have at least 8 samples.")
            processed.append(values[first:last].copy())
            h["key"] = f"{h['index']}: {h['name']}"
        n = min(map(len, processed))
        data = np.stack([values[:n] for values in processed])
    return data, fs, chosen, dict(
        analysis_start_seconds=first / fs, analysis_stop_seconds=(first + n) / fs,
        analysis_duration_seconds=n / fs, annotation_count=annotation_count, notes=notes)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pair_rows(data, fs, headers, settings, start_sec=0.0):
    for i, j in combinations(range(len(headers)), 2):
        a, b = headers[i], headers[j]
        result = compare_pair(data[i], data[j], fs,
                              unit_a=a["original_unit"], unit_b=b["original_unit"], **settings)
        yield dict(channel_a=a["key"], channel_b=b["key"],
                   start_seconds=start_sec, stop_seconds=start_sec + data.shape[1] / fs,
                   **result)


def make_matrices(rows, headers, folder):
    """Diagonal is NaN: only pairs of different channels were analyzed."""
    keys = [h["key"] for h in headers]
    lookup = {key: i for i, key in enumerate(keys)}
    matrices = {}
    for metric in METRICS:
        matrix = np.full((len(keys), len(keys)), np.nan)
        for row in rows:
            i, j = lookup[row["channel_a"]], lookup[row["channel_b"]]
            matrix[i, j] = row[metric]
            matrix[j, i] = -row[metric] if metric == "lag_seconds" else row[metric]
        with (folder / f"{metric}.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["channel", *keys])
            for key, values in zip(keys, matrix):
                writer.writerow([key, *values])
        matrices[metric] = matrix
    return matrices


def plot_results(data, fs, headers, matrices, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [h["key"] for h in headers]
    views = [("pearson_r", "Pearson r", -1, 1, "RdBu_r"),
             ("spearman_r", "Spearman rho", -1, 1, "RdBu_r"),
             ("lag_peak_abs_r", "Peak absolute lagged r", 0, 1, "viridis"),
             ("nmi", "Binned normalized MI", 0, 1, "viridis"),
             ("coherence_mean", "Mean coherence", 0, 1, "viridis"),
             ("psd_js_similarity", "PSD JS similarity", 0, 1, "viridis")]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), layout="constrained")
    for ax, (metric, title, low, high, cmap) in zip(axes.flat, views):
        palette = plt.get_cmap(cmap).copy()
        palette.set_bad("#e6e6e6")
        plotted = ax.imshow(matrices[metric], vmin=low, vmax=high, cmap=palette)
        ax.set_title(title)
        ticks = np.arange(len(labels))
        if len(labels) <= 24:
            ax.set_xticks(ticks, labels, rotation=90, fontsize=8)
            ax.set_yticks(ticks, labels, fontsize=8)
        else:
            ax.set_xlabel("Selected channel order (see channels.csv)")
            ax.set_ylabel("Selected channel order")
        fig.colorbar(plotted, ax=ax, shrink=0.75)
    fig.suptitle("Channel similarity | gray = undefined or diagonal", fontsize=15)
    fig.savefig(folder / "similarity_heatmaps.png", dpi=160)
    plt.close(fig)

    # Preview only: measurements use all selected samples without decimation.
    count = min(len(headers), 12)
    samples = min(data.shape[1], max(8, int(10 * fs)))
    stride = max(1, int(math.ceil(samples / 5000)))
    fig, ax = plt.subplots(figsize=(13, max(4, count * 0.55)), layout="constrained")
    time = np.arange(samples)[::stride] / fs
    for i in range(count):
        z = standardize(data[i])
        if z is not None:
            ax.plot(time, z[:samples:stride] + 5 * (count - 1 - i), lw=0.7)
    ax.set_yticks(5 * np.arange(count), labels[:count][::-1])
    ax.set_xlabel("Seconds from analysis start")
    ax.set_title("Waveform preview (z-scored; first 10 s, at most 12 channels)")
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(folder / "waveform_preview.png", dpi=160)
    plt.close(fig)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("edf", type=Path, help="Path to a continuous EDF/EDF+ file")
    parser.add_argument("--list-channels", action="store_true", help="Print indices, labels, native rates and units; exit")
    parser.add_argument("--channels", nargs="+", type=int, help="Zero-based indices; default all except obvious trigger/status labels")
    parser.add_argument("--out", type=Path, help="New/empty output directory; default a timestamped results directory")
    parser.add_argument("--sfreq", type=float, help="Common rate in Hz; default lowest selected native rate; downsampling only")
    parser.add_argument("--start", type=float, default=0, help="Start seconds from EDF beginning (default 0)")
    parser.add_argument("--stop", type=float, help="Exclusive stop seconds (default end)")
    parser.add_argument("--highpass", type=float, help="Optional 4th-order Butterworth high-pass cutoff Hz")
    parser.add_argument("--lowpass", type=float, help="Optional 4th-order Butterworth low-pass cutoff Hz")
    parser.add_argument("--notch", type=float, nargs="+", default=[], help="Optional notch frequencies, e.g. --notch 50 100 (Q=30)")
    parser.add_argument("--trim-sec", type=float, default=0, help="Trim this many seconds from both ends after processing")
    parser.add_argument("--segment-sec", type=float, default=2, help="Welch segment duration (default 2 s; at least 8 samples)")
    parser.add_argument("--max-lag-sec", type=float, default=0.5, help="Lag search half-width (default 0.5 s; capped at 25%% of samples)")
    parser.add_argument("--mi-bins", type=int, default=16, help="Maximum quantile bins (default 16; fewer for short intervals)")
    parser.add_argument("--fmin", type=float, default=0, help="Minimum frequency for spectral scores (default 0; DC excluded)")
    parser.add_argument("--fmax", type=float, help="Maximum frequency for spectral scores (default Nyquist)")
    parser.add_argument("--window-sec", type=float, help="Also analyze fixed windows of this duration")
    parser.add_argument("--step-sec", type=float, help="Window step (default window length)")
    parser.add_argument("--no-plots", action="store_true", help="Save CSV/JSON outputs only")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if not args.edf.is_file():
            raise ValueError(f"EDF file not found: {args.edf}")
        if args.list_channels:
            with pyedflib.EdfReader(str(args.edf)) as reader:
                for h in channel_headers(reader):
                    print(f"{h['index']:3d}  {h['name']:<24} {h['native_sfreq']:10g} Hz  {h['original_unit'] or '(unknown unit)'}")
            return 0
        numeric_args = [args.start, args.stop, args.sfreq, args.trim_sec,
                        args.highpass, args.lowpass, args.segment_sec,
                        args.max_lag_sec, args.fmin, args.fmax,
                        args.window_sec, args.step_sec, *args.notch]
        if any(v is not None and not np.isfinite(v) for v in numeric_args):
            raise ValueError("All numeric arguments must be finite.")
        if args.trim_sec < 0:
            raise ValueError("--trim-sec must be nonnegative.")
        if args.step_sec is not None and args.window_sec is None:
            raise ValueError("--step-sec requires --window-sec.")
        if args.window_sec is not None and (args.window_sec <= 0 or (args.step_sec is not None and args.step_sec <= 0)):
            raise ValueError("Window and step durations must be positive.")
        out = args.out or Path(f"edf_similarity_{datetime.now():%Y%m%d_%H%M%S_%f}")
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError("Output directory must be new or empty; choose another --out path.")
        data, fs, headers, metadata = load_edf(
            args.edf, args.channels, args.sfreq, args.start, args.stop,
            args.highpass, args.lowpass, args.notch, args.trim_sec)
        for note in metadata["notes"]:
            print(f"NOTE: {note}", file=sys.stderr)
        settings = dict(segment_sec=args.segment_sec, max_lag_sec=args.max_lag_sec,
                        mi_bins=args.mi_bins, fmin=args.fmin, fmax=args.fmax)
        print(f"Analyzing {len(headers)} channels, {data.shape[1]} samples/channel at {fs:g} Hz.")
        rows = list(pair_rows(data, fs, headers, settings, metadata["analysis_start_seconds"]))
        width = step = None
        if args.window_sec is not None:
            width = int(round(args.window_sec * fs))
            step = int(round((args.step_sec or args.window_sec) * fs))
            if width < 8 or width > data.shape[1] or step < 1:
                raise ValueError("Window must fit the selected interval and contain >=8 samples; step must be >=1 sample.")
        out.mkdir(parents=True, exist_ok=True)
        matrix_dir = out / "matrices"
        matrix_dir.mkdir()
        write_csv(out / "pairwise_similarity.csv", rows)
        write_csv(out / "channels.csv", headers)
        matrices = make_matrices(rows, headers, matrix_dir)
        if width is not None:
            with (out / "windowed_similarity.csv").open("w", newline="", encoding="utf-8-sig") as handle:
                writer = None
                starts = range(0, data.shape[1] - width + 1, step)
                for window_index, first in enumerate(starts):
                    start = metadata["analysis_start_seconds"] + first / fs
                    for row in pair_rows(data[:, first:first + width], fs, headers, settings, start):
                        row = dict(window_index=window_index, **row)
                        if writer is None:
                            writer = csv.DictWriter(handle, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
            metadata.update(window_samples=width, window_step_samples=step,
                            window_count=len(starts), window_tail_samples=data.shape[1] - (starts[-1] + width))
        if not args.no_plots:
            plot_results(data, fs, headers, matrices, out)
        metadata.update(
            source_file=args.edf.name, common_sfreq=fs, channels=headers,
            pair_count=len(rows), settings=settings,
            preprocessing=dict(highpass=args.highpass, lowpass=args.lowpass,
                               notch=args.notch, trim_sec=args.trim_sec),
            generated_utc=datetime.now(timezone.utc).isoformat(),
            versions={name: version(name) for name in ("numpy", "scipy", "pyedflib")},
            lag_convention="Positive lag_seconds: channel_b follows channel_a.",
            spectral_range_hz=[args.fmin, args.fmax if args.fmax is not None else fs / 2],
            notes=metadata["notes"] + [
                "Scores are descriptive, not statistical significance tests or causal evidence.",
                "No artifact removal or re-referencing is automatic; inspect recordings before interpreting.",
                "Windowed output omits any incomplete final window. Filters/resampling can affect interval edges.",
                "Matrices have undefined diagonals. Use amplitude_unit in pairwise CSV for RMSE/MAE units.",
            ])
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
        flagged = sum(row["status"] != "ok" for row in rows)
        print(f"Saved {len(rows)} pair comparisons to {out.resolve()}")
        if flagged:
            print(f"{flagged} pairs have notes/undefined measures; inspect the status column.")
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
