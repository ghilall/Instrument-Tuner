"""Pitch detection and a frame-by-frame tuner.

Signals and Systems term project, Project 8: A Phone-Based Instrument Tuner.

Usage:
    python tuner.py recording.wav [--method fft|interp|hps] [--frame 0.2] [--hop 0.05] [--silence -40]

The tuner is meant for one note at a time (monophonic); it cannot separate chords.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from generator import freq_to_note, load_wav

FMIN = 70.0     # lowest frequency searched [Hz]: below guitar E2 (82.4) and drop-D D2 (73.4),
                # above 50 Hz mains hum
FMAX = 2000.0   # highest fundamental searched [Hz]
EPS = 1e-12     # avoids log(0) in log|X|
TRANSITION_DB = 10.0    # frame halves differing more than this: a note starts/ends inside the frame
NOISE_MARGIN_DB = 10.0  # a voiced frame must be this much louder than the background noise
MIN_RUN_FRAMES = 3      # runs of the same note shorter than this are ignored in summaries


# ---------------------------------------------------------------------------
# Spectrum helpers
# ---------------------------------------------------------------------------
def spectrum(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    """|X[k]| of the Hann-windowed frame, k = 0..N/2, bin frequencies f_k = k fs / N.

    No zero padding on purpose: the bins are fs/N = 1/T apart (T = frame length).
    """
    x = np.asarray(x, dtype=float)
    X = np.fft.rfft(x * np.hanning(len(x)))
    return np.fft.rfftfreq(len(x), 1 / fs), np.abs(X)


def hps_score(mag: np.ndarray, n_harmonics: int = 3) -> np.ndarray:
    """log HPS(k) = sum_{h=1..H} log(|X(hk)| + floor), for every bin k with H*k in the spectrum.

    |X| decimated by h (X[::h]) is the spectrum "compressed by h"; at k = f0 all
    harmonics line up. The floor (-40 dB re. the maximum) makes an absent harmonic
    cost a fixed penalty instead of a random noise value.
    """
    floor = 1e-2 * mag.max() + EPS
    n_k = (len(mag) - 1) // n_harmonics + 1
    return sum(np.log(mag + floor)[::h][:n_k] for h in range(1, n_harmonics + 1))


def _bin_range(n_bins: int, n: int, fs: int, fmin: float, fmax: float) -> tuple[int, int]:
    """First and last bin k with fmin <= k fs / N <= fmax (and k inside the spectrum)."""
    kmin = max(int(np.ceil(fmin * n / fs)), 1)
    kmax = min(int(np.floor(fmax * n / fs)), n_bins - 1)
    if kmax < kmin:
        raise ValueError(
            f"No FFT bin between {fmin} and {fmax} Hz: frame too short ({n} samples) or fmin > fmax"
        )
    return kmin, kmax


def _vertex(logmag: np.ndarray, k: int) -> float:
    """Fractional bin of the parabola through (k-1, a), (k, b), (k+1, c), a/b/c = log|X|.

    delta = 0.5 (a - c) / (a - 2b + c).  Returns k itself if k has no neighbour, is not
    a local maximum, or the parabola is flat (then |delta| <= 0.5 is guaranteed).
    """
    if k < 1 or k > len(logmag) - 2:
        return float(k)
    a, b, c = logmag[k - 1:k + 2]
    den = a - 2 * b + c
    if den >= 0 or b < max(a, c):
        return float(k)
    return k + 0.5 * (a - c) / den


# ---------------------------------------------------------------------------
# Pitch estimators
# ---------------------------------------------------------------------------
def peak_freq(x: np.ndarray, fs: int, fmin: float = FMIN, fmax: float = FMAX) -> float:
    """Plain FFT estimate: Hann window, no zero padding, frequency of the largest bin.

    Resolution is limited to the bin spacing fs/N = 1/T.
    """
    freqs, mag = spectrum(x, fs)
    kmin, kmax = _bin_range(len(mag), len(x), fs, fmin, fmax)
    k = kmin + int(np.argmax(mag[kmin:kmax + 1]))
    return float(freqs[k])


def peak_freq_interp(x: np.ndarray, fs: int, fmin: float = FMIN, fmax: float = FMAX) -> float:
    """Like peak_freq, refined by parabolic interpolation on the log magnitude.

    With alpha, beta, gamma = log|X| at bins k-1, k, k+1:
    delta = 0.5 (alpha - gamma) / (alpha - 2 beta + gamma),  f = (k + delta) fs / N.
    """
    freqs, mag = spectrum(x, fs)
    kmin, kmax = _bin_range(len(mag), len(x), fs, fmin, fmax)
    k = kmin + int(np.argmax(mag[kmin:kmax + 1]))
    # The neighbours k-1 and k+1 may lie just outside [fmin, fmax]; that is fine.
    # _vertex only refines if bin k is a true local maximum of the whole spectrum
    # (at the edge of the search range the spectrum may still be rising).
    return float(_vertex(np.log(mag + EPS), k) * fs / len(x))


def hps_freq(
    x: np.ndarray, fs: int, n_harmonics: int = 3, fmin: float = FMIN, fmax: float = FMAX
) -> float:
    """Harmonic Product Spectrum: product of |X(k)|, |X(2k)|, ..., |X(Hk)|; the fundamental lines up.

    Works even if the fundamental itself is weak or missing.

    1. log HPS(k) = sum_{h=1..H} log|X(hk)|  (|X| decimated by h, i.e. X[::h]).
       A floor of -40 dB (re. the maximum) is added to |X|, so an absent harmonic
       costs a fixed penalty instead of a random noise value.
    2. Only local maxima (peaks) of the HPS are candidates. Peaks within a factor 10
       of the best product are treated as a tie and the lowest one is taken
       (a harmonic tone also scores well one octave up).
    3. Refinement: around bins h*k (+-1 bin, h = 1..H) take the strongest harmonic,
       interpolate it parabolically and divide by h -> f0 = f_h / h.
       If only one harmonic is clearly present (> -30 dB), e.g. a pure sine, the
       HPS cannot tell which harmonic it is; that peak is taken as the fundamental.
    4. Safety: a result outside [fmin, fmax] falls back to peak_freq_interp.
    """
    n, H = len(x), n_harmonics
    _, mag = spectrum(x, fs)
    floor = 1e-2 * mag.max() + EPS                 # -40 dB: below this counts as "absent"
    score = hps_score(mag, H)
    n_k = len(score)
    try:
        kmin, kmax = _bin_range(n_k, n, fs, fmin, fmax)
    except ValueError:                             # frame too short for H harmonics
        return peak_freq_interp(x, fs, fmin, fmax)

    ks = np.arange(kmin, kmax + 1)
    left = score[np.maximum(ks - 1, 0)]
    right = score[np.minimum(ks + 1, n_k - 1)]
    peaks = ks[(score[ks] >= left) & (score[ks] >= right)]
    if len(peaks) == 0:                            # HPS only rises or falls: take the maximum
        peaks = ks[[int(np.argmax(score[ks]))]]
    best = score[peaks].max()
    k = int(peaks[score[peaks] >= best - np.log(10)][0])   # lowest peak in the tie

    best_h, best_j, present = 1, k, 0
    for h in range(1, H + 1):
        j = h * k - 1 + int(np.argmax(mag[h * k - 1:h * k + 2]))
        present += mag[j] > 3 * floor              # clearly above the -40 dB floor
        if mag[j] > mag[best_j]:
            best_h, best_j = h, j
    if present < 2:
        best_h = 1
    f0 = float(_vertex(np.log(mag + EPS), best_j) * fs / n / best_h)
    if not fmin <= f0 <= fmax:
        return peak_freq_interp(x, fs, fmin, fmax)
    return f0


def estimate(x: np.ndarray, fs: int, method: str = "interp", **kwargs) -> float:
    """Dispatch to 'fft' (peak_freq), 'interp' (peak_freq_interp) or 'hps' (hps_freq)."""
    methods = {"fft": peak_freq, "interp": peak_freq_interp, "hps": hps_freq}
    if method not in methods:
        raise ValueError(f"Unknown method {method!r}, use one of {sorted(methods)}")
    return methods[method](x, fs, **kwargs)


# ---------------------------------------------------------------------------
# Frame-by-frame tuner
# ---------------------------------------------------------------------------
def track(
    x: np.ndarray,
    fs: int,
    frame: float = 0.2,
    hop: float = 0.05,
    method: str = "hps",
    silence_db: float = -40.0,
) -> list[tuple[float, float | None, str | None, float | None]]:
    """Process a recording in short frames.

    Returns [(t_center, freq, note, cents), ...]. A frame gives (t, None, None, None) if
    - it is silent: its RMS is below the threshold (see below), or
    - a note starts or ends inside it: the RMS of its two halves differs by more than
      TRANSITION_DB. Such a frame mixes a note with silence; the cut acts like a sharp
      window edge, its spectrum leaks and the estimate is unreliable.
    Silence threshold = the larger of
      (a) silence_db below the loudest frame, and
      (b) NOISE_MARGIN_DB above the background noise (10th percentile of the frame RMS),
          but at most 10 dB below the loudest frame (so a file without pauses still works).
    (b) keeps room noise between notes from being read as random notes.
    The last partial frame (fewer than hop samples) is not analysed.
    """
    if not frame > 0 or not hop > 0:
        raise ValueError(f"frame and hop must be positive, got frame={frame}, hop={hop}")
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return []
    x = x - x.mean()                               # remove a DC offset (it would count as "sound")
    n = min(int(round(frame * fs)), len(x))        # shorter signal -> one single frame
    step = max(int(round(hop * fs)), 1)
    starts = range(0, len(x) - n + 1, step)
    rms = np.array([np.sqrt(np.mean(x[s:s + n] ** 2)) for s in starts])
    db = lambda v: 10 ** (v / 20)                  # dB -> amplitude ratio
    noise_based = min(np.percentile(rms, 10) * db(NOISE_MARGIN_DB), rms.max() * db(-10))
    threshold = max(rms.max() * db(silence_db), noise_based)

    def half_rms(seg: np.ndarray) -> float:
        return float(np.sqrt(np.mean(seg ** 2))) + EPS

    result = []
    for s, r in zip(starts, rms):
        t = (s + n / 2) / fs
        first, second = half_rms(x[s:s + n // 2]), half_rms(x[s + n // 2:s + n])
        transition = abs(20 * np.log10(first / second)) > TRANSITION_DB
        if r == 0 or r < threshold or transition:
            result.append((t, None, None, None))
            continue
        f = estimate(x[s:s + n], fs, method)
        note, cents = freq_to_note(f)               # cents = 1200 log2(f / f_ref)
        result.append((t, f, note, cents))
    return result


def note_runs(rows, min_frames: int = MIN_RUN_FRAMES) -> list[tuple[str, float, float, float, float, int]]:
    """Group consecutive voiced frames with the same note name.

    A silent or skipped frame (freq None) ends a run, so the same note played twice
    with a pause between gives two runs.
    Returns [(note, t_start, t_end, f_median, cents, n_frames), ...] for runs of at least
    min_frames frames (shorter runs are usually noise or a note change). The note and
    cents are recomputed from the median frequency of the run.
    """
    runs: list[list] = []                          # [note, t_start, t_end, [freqs]]
    open_run = False                               # False after a silent frame
    for t, f, note, _ in rows:
        if f is None:
            open_run = False
            continue
        if open_run and runs[-1][0] == note:
            runs[-1][2] = t
            runs[-1][3].append(f)
        else:
            runs.append([note, t, t, [f]])
            open_run = True
    result = []
    for _, t0, t1, freqs in runs:
        if len(freqs) >= min_frames:
            f_med = float(np.median(freqs))
            name, cents = freq_to_note(f_med)
            result.append((name, t0, t1, f_med, cents, len(freqs)))
    return result


def _positive(value: str) -> float:
    """argparse type: a float > 0."""
    v = float(value)
    if v <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {value}")
    return v


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Frame-by-frame instrument tuner.")
    # nargs="+": an unquoted path with spaces arrives as several words; they are joined again
    parser.add_argument("wav", nargs="+",
                        help="recording (WAV file); a path with spaces is best put in quotes")
    parser.add_argument("--method", default="hps", choices=["fft", "interp", "hps"])
    parser.add_argument("--frame", type=_positive, default=0.2, help="frame length [s]")
    parser.add_argument("--hop", type=_positive, default=0.05, help="hop between frames [s]")
    parser.add_argument("--silence", type=float, default=-40.0,
                        help="silence threshold [dB] relative to the loudest frame")
    args = parser.parse_args()

    # clear messages for a wrong path or a non-WAV file (exit code 2, like other bad options)
    wav_path = Path(" ".join(args.wav))
    if wav_path.is_dir():
        parser.error(f"{wav_path.resolve()} is a folder, not a file: give the path of a WAV file")
    if not wav_path.is_file():
        parser.error(f"file not found: {wav_path.resolve()}\n"
                     "  (if the path contains spaces, put it in quotes)")
    if wav_path.suffix.lower() != ".wav":
        parser.error(f"'{wav_path.name}' is not a WAV file; only WAV is supported. "
                     "Convert it to WAV first (e.g. with Audacity).")

    try:
        signal, rate = load_wav(wav_path)
    except ValueError:                             # e.g. an MP3 renamed to .wav
        parser.error(f"could not read '{wav_path.name}' as a WAV file (wrong format inside?); "
                     "convert it to WAV (e.g. with Audacity).")
    rows = track(signal, rate, frame=args.frame, hop=args.hop, method=args.method,
                 silence_db=args.silence)
    for t, f, note, cents in rows:
        if f is None:
            print(f"t={t:6.2f} s   --")
        else:
            print(f"t={t:6.2f} s   {note:<3}  {cents:+5.1f} cent   ({f:.2f} Hz)")

    print(f"\nSummary (median of each run of >= {MIN_RUN_FRAMES} frames with the same note):")
    runs = note_runs(rows)
    if not runs:
        print("  no stable note found")
    for name, t0, t1, f_med, cents, count in runs:
        print(f"  {t0:6.2f}-{t1:6.2f} s   {name:<3}  {cents:+5.1f} cent   "
              f"({f_med:.2f} Hz, {count} frames)")
