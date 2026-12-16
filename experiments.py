"""Experiments for the Project 8 report: every figure and table comes from one function.

Usage:
    python experiments.py        # run all experiments
    python experiments.py 2 3    # run only experiments 2 and 3

Outputs go to output/ (PNG figures, CSV tables). Random numbers use a fixed seed,
so every run gives the same numbers.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

import generator as g
import tuner as t

OUTPUT_DIR = Path(__file__).parent / "output"
RECORDINGS_DIR = Path(__file__).parent / "recordings"
# audio formats a phone may save that load_wav cannot read (only WAV is supported)
NON_WAV_AUDIO = (".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".3gp", ".amr", ".wma")
SEED = 2026

GUITAR = (1.0, 0.5, 0.35, 0.25, 0.15, 0.1)      # harmonic amplitudes of a guitar-like test tone
METHODS = ("fft", "interp", "hps")
METHOD_LABEL = {"fft": "Plain FFT", "interp": "Parabolic interpolation", "hps": "Harmonic product spectrum"}
# Colour-blind-safe categorical palette, fixed order. Each method also has its own marker
# and line style, so the figures still work when printed in grey scale.
METHOD_STYLE = {
    "fft": dict(color="#257de0", marker="o", linestyle="-"),
    "interp": dict(color="#f47230", marker="s", linestyle="--"),
    "hps": dict(color="#00b894", marker="^", linestyle=":"),
}
TEXT_GREY = "#5f5f5f"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def new_figure(width: float = 6.4, height: float = 3.6):
    """A figure with the report's style: thin recessive grid, no top/right spines."""
    import matplotlib
    matplotlib.use("Agg")                      # no window, just files
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(width, height))
    ax.grid(True, color="#e3e3e3", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def save_figure(fig, name: str) -> Path:
    """Save as output/<name>.png at 200 dpi and close the figure."""
    import matplotlib.pyplot as plt
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  wrote {path.relative_to(OUTPUT_DIR.parent)}")
    return path


def save_csv(name: str, header: list[str], rows: list[list]) -> Path:
    """Save a table as output/<name>.csv (floats rounded to 4 decimals)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow([round(v, 4) if isinstance(v, float) else v for v in row])
    print(f"  wrote {path.relative_to(OUTPUT_DIR.parent)}")
    return path


def cents_error(f_est: float, f_true: float) -> float:
    """Estimation error in cents: 1200 log2(f_est / f_true)."""
    return 1200 * np.log2(f_est / f_true)


# ---------------------------------------------------------------------------
# Experiments 1-3: spectrum, resolution (item 4), interpolation (item 5)
# ---------------------------------------------------------------------------
def exp1_spectrum() -> None:
    """Figure 1: spectrum of a synthetic guitar-like E2 with the fundamental and harmonics marked.

    A 1 s E2 with the GUITAR harmonic amplitudes is Hann-windowed and transformed.
    The FFT is zero-padded 8x here only to draw a smooth curve: zero padding interpolates
    the DTFT but adds no resolution. This figure shows the content of the note, not the
    resolution (that is experiment 2).
    """
    fs, f0 = g.FS, g.note_to_freq("E2")
    x = g.generate_note("E2", 1.0, fs=fs, harmonics=GUITAR)
    n_fft = 8 * len(x)                                   # zero padding: smooth curve only
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)), n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1 / fs)
    level_db = 20 * np.log10(X / X.max() + 1e-12)        # 0 dB = strongest component

    fig, ax = new_figure()
    ax.plot(freqs, level_db, color=METHOD_STYLE["fft"]["color"], linewidth=1.5)
    rows = []
    for k in range(1, len(GUITAR) + 1):
        fk = k * f0
        i = int(np.argmin(np.abs(freqs - fk)))
        rows.append([k, float(fk), float(level_db[i])])
        ax.axvline(fk, color=TEXT_GREY, linestyle=":", linewidth=0.8, zorder=0)
        # f0 label on two lines so it fits between the f0 and 2f0 lines
        label = f"f0 =\n{f0:.1f} Hz" if k == 1 else f"{k}f0"
        ax.text(fk + 4, 6, label, color=TEXT_GREY, fontsize=8, va="top")
    ax.set_xlim(0, 600)
    ax.set_ylim(-80, 8)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Magnitude [dB re. max]")
    save_figure(fig, "fig1_spectrum")
    save_csv("fig1_spectrum", ["harmonic", "frequency_hz", "level_db"], rows)


def exp2_resolution() -> None:
    """Item 4: plain-FFT error vs recording length; how long for 1-cent accuracy at E2?

    Theory: the plain FFT returns the nearest bin; bins are 1/T apart, so the worst error
    is half a bin, 1/(2T) Hz, i.e. 1200 log2(1 + 1/(2 T f0)) cents.
    """
    fs, f_e2 = g.FS, g.note_to_freq("E2")
    one_cent = 2 ** (1 / 1200) - 1                       # relative frequency step of 1 cent
    t_worst = 1 / (2 * f_e2 * one_cent)                  # half a bin = 1 cent
    t_bin = 1 / (f_e2 * one_cent)                        # bin spacing = 1 cent
    print(f"  E2 = {f_e2:.2f} Hz, 1 cent = {f_e2 * one_cent:.4f} Hz")
    print(f"  T for 1-cent worst case (half bin): {t_worst:.1f} s; for 1-cent bin spacing: {t_bin:.1f} s")

    lengths = (0.1, 0.2, 0.5, 1, 2, 5, 10, 20)
    rows, worst = [], {}
    for note in ("E2", "A4"):
        f_ref = g.note_to_freq(note)
        worst[note] = []
        for T in lengths:
            detunes = np.linspace(-50, 50, 41 if T < 10 else 21)   # fewer for long (slow) signals
            errs = [abs(cents_error(t.peak_freq(g.generate_note(note, T, fs=fs, harmonics=GUITAR,
                                                                detune_cents=d), fs),
                                    g.detune(f_ref, d))) for d in detunes]
            theory = 1200 * np.log2(1 + 1 / (2 * T * f_ref))
            worst[note].append(max(errs))
            rows.append([note, float(T), 1 / T, float(theory), float(max(errs)), float(np.mean(errs))])

    fig, ax = new_figure()
    t_fine = np.logspace(-1, np.log10(20), 200)
    for note, key in (("E2", "fft"), ("A4", "interp")):
        style = METHOD_STYLE[key]
        f_ref = g.note_to_freq(note)
        ax.plot(t_fine, 1200 * np.log2(1 + 1 / (2 * t_fine * f_ref)), color=style["color"], linewidth=0.8)
        ax.plot(lengths, worst[note], linestyle="none", marker=style["marker"], markersize=5,
                color=style["color"], label=f"{note} measured (line: theory)")
    ax.axhline(1, color=TEXT_GREY, linestyle="--", linewidth=0.8)
    ax.text(0.105, 1.08, "1 cent", color=TEXT_GREY, fontsize=8, va="bottom")
    ax.axvline(t_worst, color=TEXT_GREY, linestyle=":", linewidth=0.8)
    ax.text(t_worst * 1.07, 20, f"≈{t_worst:.1f} s", color=TEXT_GREY, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Recording length T [s]")
    ax.set_ylabel("Worst-case |error| [cent]")
    ax.legend(frameon=False)
    save_figure(fig, "fig2_resolution")
    save_csv("fig2_resolution", ["note", "T_s", "bin_spacing_hz", "theory_worst_cents",
                                 "measured_worst_cents", "measured_mean_cents"], rows)


def exp3_interpolation() -> None:
    """Item 5: plain FFT vs parabolic interpolation (and HPS) error vs frame length.

    30 random detunes in +-50 cents, GUITAR harmonics, 30 dB SNR. The parabola through
    log|X| at the peak bin and its two neighbours finds the peak between bins.
    On these tones the fundamental is the strongest harmonic, so HPS refines on the
    same peak and its curve lies exactly on top of the interpolation curve.
    """
    fs, rng = g.FS, np.random.default_rng(SEED)
    lengths = (0.05, 0.1, 0.2, 0.5, 1, 2)
    rows, worst_e2 = [], {m: [] for m in METHODS}
    for note in ("E2", "A2"):
        f_ref = g.note_to_freq(note)
        for T in lengths:
            errs = {m: [] for m in METHODS}
            for d in rng.uniform(-50, 50, 30):
                x = g.generate_note(note, T, fs=fs, harmonics=GUITAR, detune_cents=d,
                                    noise_snr_db=30, rng=rng)
                for m in METHODS:            # same noisy signal for every method: fair comparison
                    errs[m].append(abs(cents_error(t.estimate(x, fs, m), g.detune(f_ref, d))))
            for m in METHODS:
                rows.append([note, float(T), m, float(np.mean(errs[m])), float(np.max(errs[m]))])
                if note == "E2":
                    worst_e2[m].append(float(np.max(errs[m])))

    fig, ax = new_figure()
    for m in METHODS:
        ax.plot(lengths, worst_e2[m], label=METHOD_LABEL[m], linewidth=1.5, markersize=5,
                **METHOD_STYLE[m])
    ax.axhline(1, color=TEXT_GREY, linestyle="--", linewidth=0.8)
    ax.text(0.052, 1.1, "1 cent", color=TEXT_GREY, fontsize=8, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frame length T [s]")
    ax.set_ylabel("Worst |error| for E2 [cent]")
    ax.legend(frameon=False)
    save_figure(fig, "fig3_interpolation")
    save_csv("fig3_interpolation", ["note", "T_s", "method", "mean_abs_cents", "max_abs_cents"], rows)
    for T in (0.2, 1):
        i = lengths.index(T)
        print(f"  E2, T = {T} s, worst |error|: " +
              ", ".join(f"{m} {worst_e2[m][i]:.2f}" for m in METHODS) + " cents")


# ---------------------------------------------------------------------------
# Experiments 4-6: weak fundamental (item 6), noise, real recordings (items 1-3, 7)
# ---------------------------------------------------------------------------
def _trial(note: str, cents: float, method: str, profile, snr_db: float, rng) -> tuple[bool, float]:
    """One 0.2 s test frame: is the note named correctly, and the cents error of the estimate."""
    x = g.generate_note(note, 0.2, harmonics=profile, detune_cents=cents,
                        noise_snr_db=snr_db, rng=rng)
    f_true = g.detune(g.note_to_freq(note), cents)
    f_est = t.estimate(x, g.FS, method)
    return g.freq_to_note(f_est)[0] == note, cents_error(f_est, f_true)


def _score(results: list[tuple[bool, float]]) -> tuple[float, float]:
    """% correct note names and median |cents error| over the correctly named notes."""
    ok = [abs(err) for correct, err in results if correct]
    pct = 100.0 * len(ok) / len(results)
    return pct, (float(np.median(ok)) if ok else float("nan"))


def _style_axes(ax) -> None:
    """Same look as new_figure() for axes made with plt.subplots."""
    ax.grid(True, color="#e3e3e3", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ---------------------------------------------------------------------------
# Experiment 4: weak / missing fundamental (item 6)
# ---------------------------------------------------------------------------
PROFILES = {
    "Normal": GUITAR,
    "Weak fundamental": (0.1, 1, 0.7, 0.5, 0.3),
    "Missing fundamental": (0, 1, 0.8, 0.6, 0.4),
    "2nd harmonic dominant": (0.4, 1, 0.8, 0.5, 0.3),
}


def exp4_weak_fundamental() -> None:
    """Item 6: note-naming accuracy of the three methods when the fundamental is weak/missing.

    When the 2nd harmonic is the strongest peak, a peak picker (fft, interp) finds 2 f0
    and names the note one octave too high. HPS adds log|X(k)| + log|X(2k)| + log|X(3k)|:
    only at k = f0 do all harmonics line up, so it should still find the fundamental.
    """
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(SEED)
    detunes = rng.uniform(-40, 40, size=(len(g.GUITAR_STRINGS), 20))   # same detunes for all
    rows, pct = [], {m: [] for m in METHODS}
    for profile, amps in PROFILES.items():
        for m in METHODS:
            res = [_trial(note, c, m, amps, 30, rng)
                   for note, cs in zip(g.GUITAR_STRINGS, detunes) for c in cs]
            p, med = _score(res)
            pct[m].append(p)
            rows.append([profile, m, p, med])
            print(f"  {profile:<22} {m:<7} {p:5.1f} % correct   median |err| {med:5.2f} cent")
    save_csv("fig4_weak_fundamental", ["profile", "method", "correct_pct", "median_abs_cents_correct"], rows)

    # Per string, normal tone: shows that the plain FFT fails on E2 because of resolution
    per_string = []
    print("  Normal tone, correct note names per string [%]:")
    for note, cs in zip(g.GUITAR_STRINGS, detunes):
        pcts = [_score([_trial(note, c, m, GUITAR, 30, rng) for c in cs])[0] for m in METHODS]
        per_string.append([note] + pcts)
        print(f"    {note:<3} " + "  ".join(f"{m} {p:5.1f}" for m, p in zip(METHODS, pcts)))
    save_csv("fig4_per_string", ["string"] + [f"{m}_correct_pct" for m in METHODS], per_string)

    # Grouped bar chart: x = tone profile, one bar per method (colour + hatch for print)
    fig, ax = new_figure(6.4, 3.6)
    x, width = np.arange(len(PROFILES)), 0.26
    for i, (m, hatch) in enumerate(zip(METHODS, ("", "//", ".."))):
        bars = ax.bar(x + (i - 1) * width, pct[m], width, label=METHOD_LABEL[m],
                      color=METHOD_STYLE[m]["color"], hatch=hatch, edgecolor="white", linewidth=0.5)
        ax.bar_label(bars, fmt="%.0f", fontsize=7, color=TEXT_GREY, padding=1)
    ax.set_xticks(x, [name.replace(" ", "\n", 1) for name in PROFILES])
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Correct note names [%]")
    ax.set_xlabel("Tone profile (harmonic amplitudes)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    save_figure(fig, "fig4_weak_fundamental")

    # Example: missing-fundamental E2, spectrum (no peak at f0) vs HPS score (peak at f0)
    f0 = g.note_to_freq("E2")
    xs = g.generate_note("E2", 1.0, harmonics=PROFILES["Missing fundamental"])
    freqs, mag = t.spectrum(xs, g.FS)
    score = t.hps_score(mag, 3)                           # log of |X(k)||X(2k)||X(3k)|, as in hps_freq
    n_k = len(score)
    score_db = 20 / np.log(10) * (score - score.max())    # natural log -> dB, 0 dB at the maximum
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True)
    ax1.plot(freqs, 20 * np.log10(mag / mag.max() + 1e-12), color=METHOD_STYLE["fft"]["color"], linewidth=1.5)
    ax1.set_ylabel("Magnitude [dB re. max]")
    ax1.set_ylim(-80, 5)
    ax2.plot(freqs[:n_k], score_db, color=METHOD_STYLE["hps"]["color"], linewidth=1.5)
    ax2.set_ylabel("HPS score [dB]")
    ax2.set_ylim(-120, 10)
    ax2.set_xlabel("Frequency [Hz]")
    for ax in (ax1, ax2):
        _style_axes(ax)
        ax.axvline(f0, color=TEXT_GREY, linestyle=":", linewidth=1.2)
        ax.set_xlim(0, 500)
    ax1.text(f0 + 5, -72, f"true $f_0$ = {f0:.1f} Hz (no peak)", color=TEXT_GREY, fontsize=8)
    ax2.text(f0 - 5, -6, "peak at $f_0$", color=TEXT_GREY, fontsize=8, ha="right")
    # 2 f0 also scores high (its own harmonics 2, 4, 6 f0 are partly present). tuner.hps_freq
    # treats peaks within a factor 10 of the best (20 dB) as a tie and takes the lowest one.
    ax2.axhline(-20, color=TEXT_GREY, linestyle="--", linewidth=0.8)
    ax2.text(495, -27, "tie band (best / 10): lowest peak wins", color=TEXT_GREY, fontsize=8,
             ha="right", va="top")
    save_figure(fig, "fig4b_hps_example")


# ---------------------------------------------------------------------------
# Experiment 5: noise robustness
# ---------------------------------------------------------------------------
def exp5_noise() -> None:
    """Noise robustness: note accuracy and cents error vs SNR.

    White Gaussian noise spreads its power evenly over all FFT bins (0..fs/2 = 22 kHz),
    while a harmonic puts its power in a few bins. A 0.2 s frame has N = 8820 samples,
    so the peak still stands out of the noise floor at negative SNR (processing gain of
    about 10 log10(N/2) = 36 dB). Real room noise sits at low frequencies, so real
    recordings are harder than this figure suggests.
    The flat ~81 % of the plain FFT is a resolution effect, not a noise effect: with
    5 Hz bins (0.2 s), the bins next to E2 are 80 Hz (D#2) and 85 Hz (F2), so the plain
    FFT can never name E2 (see the per-string table printed by experiment 4).
    """
    snrs = (-10, -5, 0, 5, 10, 20, 30)
    rng = np.random.default_rng(SEED)
    detunes = rng.uniform(-40, 40, size=(len(g.GUITAR_STRINGS), 30))
    pct = {m: [] for m in METHODS}
    med = {m: [] for m in METHODS}
    rows = []
    for snr in snrs:
        for m in METHODS:
            res = [_trial(note, c, m, GUITAR, snr, rng)
                   for note, cs in zip(g.GUITAR_STRINGS, detunes) for c in cs]
            p, e = _score(res)
            pct[m].append(p)
            med[m].append(e)
            rows.append([snr, m, p, e])
            print(f"  SNR {snr:+3d} dB  {m:<7} {p:5.1f} % correct   median |err| {e:5.2f} cent")
    save_csv("fig5_noise", ["snr_db", "method", "correct_pct", "median_abs_cents_correct"], rows)

    # Figure 5: % correct note names vs SNR
    fig, ax = new_figure()
    for m in METHODS:
        ax.plot(snrs, pct[m], label=METHOD_LABEL[m], linewidth=1.5, markersize=5, **METHOD_STYLE[m])
    ax.set_xlabel("SNR [dB]")
    ax.set_ylabel("Correct note names [%]")
    ax.set_ylim(0, 105)
    ax.set_xticks(snrs)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save_figure(fig, "fig5_noise")

    # Figure 5b: median |cents error| of the correctly named notes vs SNR (log scale)
    fig, ax = new_figure()
    for m in METHODS:
        ax.plot(snrs, med[m], label=METHOD_LABEL[m], linewidth=1.5, markersize=5, **METHOD_STYLE[m])
    ax.set_yscale("log")
    ax.set_yticks([0.3, 1, 3, 10], ["0.3", "1", "3", "10"])
    ax.minorticks_off()
    ax.set_xlabel("SNR [dB]")
    ax.set_ylabel("Median |error| of correct notes [cent]")
    ax.set_xticks(snrs)
    ax.legend(frameon=False, fontsize=8)
    save_figure(fig, "fig5b_noise_cents")


# ---------------------------------------------------------------------------
# Experiment 6: real recordings (items 1, 2, 3, 7)
# ---------------------------------------------------------------------------
def _expected_note(stem: str) -> str | None:
    """Note name in a file name: 'gitar_E2' -> 'E2', 'gitar_e2' -> 'E2', 'melody' -> None.

    The first token that is a note name wins; the letter may be lower case.
    """
    for token in stem.replace("-", "_").replace(" ", "_").split("_"):
        try:
            return g.midi_to_name(g.note_to_midi(token[:1].upper() + token[1:]))  # 'Bb3' -> 'A#3'
        except ValueError:
            pass
    return None


def _main_note(rows) -> tuple[str | None, float | None, float | None]:
    """The note of a one-note recording: the note name with the most voiced frames.

    Frames are counted over the whole file, not per run, so short dropouts (silent
    frames) that split the note into pieces do not matter. The frequency is the median
    of all frames with that name; note and cents are recomputed from it (as in
    tuner.note_runs). Returns (None, None, None) if that note has fewer than
    MIN_RUN_FRAMES frames. For a file with several notes this is only the most
    frequent one: record one note per file.
    """
    freqs_by_note: dict[str, list[float]] = {}
    for _, f, note, _ in rows:
        if f is not None:
            freqs_by_note.setdefault(note, []).append(f)
    if not freqs_by_note:
        return None, None, None
    freqs = max(freqs_by_note.values(), key=len)   # ties: the note heard first
    if len(freqs) < t.MIN_RUN_FRAMES:
        return None, None, None
    f_med = float(np.median(freqs))
    note, cents = g.freq_to_note(f_med)
    return note, cents, f_med


def _plot_recording(stem: str, x: np.ndarray, fs: int, f0: float | None, rows) -> None:
    """Spectrum of the loudest 1 s (compare with Figure 1) and the hps pitch track in cents."""
    # Spectrum of the loudest 1 s segment, Hann window, in dB (same idea as Figure 1)
    n = min(fs, len(x))
    hop = max(fs // 20, 1)
    starts = range(0, len(x) - n + 1, hop)
    s = max(starts, key=lambda s: np.sum(x[s:s + n] ** 2))
    freqs, mag = t.spectrum(x[s:s + n], fs)
    fig, ax = new_figure()
    ax.plot(freqs, 20 * np.log10(mag / mag.max() + 1e-12), color=METHOD_STYLE["fft"]["color"], linewidth=1.5)
    if f0 is not None:
        for h in range(1, min(int(1000 // f0), 8) + 1):   # f0 and up to 8 harmonics below 1 kHz
            ax.axvline(h * f0, color=TEXT_GREY, linestyle=":", linewidth=1)
            ax.text(h * f0, 3, "$f_0$" if h == 1 else f"{h}$f_0$", color=TEXT_GREY,
                    fontsize=7, ha="center", va="bottom")
    ax.set_xlim(0, 1000)
    ax.set_ylim(-90, 12)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Magnitude [dB re. max]")
    save_figure(fig, f"rec_{stem}_spectrum")

    # Pitch track: cents error of every voiced frame, note name written at the start of each run
    fig, ax = new_figure()
    voiced = [(tc, note, c) for tc, f, note, c in rows if f is not None]
    if voiced:
        ax.plot([v[0] for v in voiced], [v[2] for v in voiced], linewidth=0, markersize=4,
                **{**METHOD_STYLE["hps"], "linestyle": "none"})
    last_note, last_t = None, -1e9
    for tc, note, c in voiced:
        if note != last_note and tc - last_t > 0.3:    # sparse: not closer than 0.3 s
            ax.annotate(note, (tc, 42), color=TEXT_GREY, fontsize=8, ha="left")
            last_t = tc
        last_note = note
    ax.axhline(0, color=TEXT_GREY, linewidth=0.8)
    ax.set_ylim(-50, 50)
    ax.set_xlim(0, len(x) / fs)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Tuning error [cent]")
    save_figure(fig, f"rec_{stem}_pitch")


def exp6_recordings(folder: Path = RECORDINGS_DIR) -> None:
    """Items 1, 2, 3, 7 on real phone recordings in recordings/ (skips if there are none).

    Every WAV is processed like the tuner program does (item 7): 0.2 s frames, 50 ms hop.
    The note of the file is the median frequency of the longest run of equal note names.
    The expected note is read from the file name (e.g. guitar_E2.wav, E2_take2.wav).
    """
    folder = Path(folder)
    # .wav in any letter case (glob is case-sensitive on macOS/Linux)
    found = sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []
    files = [p for p in found if p.suffix.lower() == ".wav"]
    # other audio formats cannot be read: say so instead of skipping them silently
    for p in found:
        if p.suffix.lower() in NON_WAV_AUDIO:
            print(f"  warning: '{p.name}' is not a WAV file and is skipped: convert it to WAV "
                  "(e.g. Audacity: File > Export > Export as WAV).")
    if not files:
        print(f"  no recordings found in {folder}\n"
              "  -> put phone recordings (WAV, one note per file) in that folder and\n"
              "     put the played note in the file name, e.g. guitar_E2.wav, A2_take2.wav,\n"
              "     piano_A4.wav (tokens separated by _ - or space). Skipped.")
        return

    header = ["file", "expected", "fs_hz", "duration_s"]
    for m in METHODS:
        header += [f"{m}_note", f"{m}_cents", f"{m}_correct"]
    rows, n_correct = [], {m: 0 for m in METHODS}
    for path in files:
        try:
            x, fs = g.load_wav(path)
        except ValueError:                         # e.g. an MP3 renamed to .wav
            print(f"  warning: could not read '{path.name}' as a WAV file and it is skipped: "
                  "convert it to WAV (e.g. Audacity: File > Export > Export as WAV).")
            continue
        expected = _expected_note(path.stem)
        if expected is None:
            print(f"  warning: no note name in '{path.name}' (use e.g. gitar_E2.wav); "
                  "it is not counted as right or wrong")
        row = [path.name, expected or "?", fs, len(x) / fs]
        for m in METHODS:
            frames = t.track(x, fs, frame=0.2, hop=0.05, method=m)
            note, cents, f_med = _main_note(frames)
            correct = "?" if expected is None else ("yes" if note == expected else "no")
            n_correct[m] += correct == "yes"
            row += [note or "-", float(cents) if cents is not None else "", correct]
            if m == "hps":
                hps_frames, hps_f0 = frames, f_med
        rows.append(row)
        _plot_recording(path.stem.replace(" ", "_"), x, fs, hps_f0, hps_frames)
    if not rows:                                   # every WAV was unreadable
        print("  no readable WAV recordings. Skipped.")
        return
    save_csv("recordings_results", header, rows)

    # Readable console table
    w = max(len(r[0]) for r in rows) + 2           # width of the file-name column
    print(f"\n  {'file':<{w}}{'expected':>9}{'fs':>7}{'dur':>6}" +
          "".join(f"{m:>16}" for m in METHODS))
    for r in rows:
        cells = [f"{r[4 + 3 * i]} {r[5 + 3 * i]:+.1f} {r[6 + 3 * i]}" if r[5 + 3 * i] != ""
                 else f"- {r[6 + 3 * i]}" for i in range(len(METHODS))]
        print(f"  {r[0]:<{w}}{r[1]:>9}{r[2]:>7}{r[3]:>6.1f}" + "".join(f"{c:>16}" for c in cells))
    n_known = sum(r[1] != "?" for r in rows)
    print("  correct (files with a note in the name, n = %d): " % n_known +
          ", ".join(f"{m} {n_correct[m]}/{n_known}" for m in METHODS))


# ---------------------------------------------------------------------------
# Experiment 7: the frame-by-frame tuner on a synthetic recording (item 7)
# ---------------------------------------------------------------------------
def exp7_tracker() -> None:
    """Item 7: the frame-by-frame tuner on a synthetic 'recording' with known notes.

    The six open strings are plucked one after another (decaying guitar-like tones,
    random detune, 30 dB noise, 0.3 s pauses). tuner.track processes the signal in
    0.2 s frames with a 50 ms hop; each voiced frame is compared with the true note.
    """
    rng = np.random.default_rng(SEED)
    detunes = rng.uniform(-30, 30, len(g.GUITAR_STRINGS))
    notes = [(g.detune(g.note_to_freq(s), d), 1.5) for s, d in zip(g.GUITAR_STRINGS, detunes)]
    x, truth = g.generate_melody(notes, gap=0.3, harmonics=GUITAR, decay=1.0,
                                 noise_snr_db=30, rng=rng)
    rows = t.track(x, g.FS, frame=0.2, hop=0.05, method="hps")

    table, times, errs = [], [], []
    for (t0, t1, f0), string in zip(truth, g.GUITAR_STRINGS):
        voiced = [(tc, f) for tc, f, _, _ in rows if f is not None and t0 <= tc <= t1]
        correct = [(tc, f) for tc, f in voiced if g.freq_to_note(f)[0] == string]
        err = [cents_error(f, f0) for _, f in correct]
        times += [tc for tc, _ in correct]
        errs += err
        median = float(np.median(np.abs(err))) if err else float("nan")
        table.append([string, f0, len(voiced), len(correct), median])
        print(f"  {string:<3} true {f0:7.2f} Hz: {len(correct)}/{len(voiced)} voiced frames "
              f"named correctly, median |error| {median:.2f} cent")
    save_csv("fig7_tracker", ["string", "true_f0_hz", "voiced_frames", "correct_frames",
                              "median_abs_cents"], table)

    # Figure 7: estimation error of every correctly named frame over time
    fig, ax = new_figure()
    ax.plot(times, errs, linestyle="none", marker=METHOD_STYLE["hps"]["marker"], markersize=4,
            color=METHOD_STYLE["hps"]["color"])
    for (t0, t1, _), string in zip(truth, g.GUITAR_STRINGS):
        ax.axvspan(t0, t1, color="#f0f0f0", zorder=0)        # where each string sounds
        ax.text((t0 + t1) / 2, 4.3, string, color=TEXT_GREY, fontsize=8, ha="center")
    ax.axhline(0, color=TEXT_GREY, linewidth=0.8)
    ax.set_ylim(-5, 5)
    ax.set_xlim(0, len(x) / g.FS)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Estimation error [cent]")
    save_figure(fig, "fig7_tracker")


EXPERIMENTS = {
    "1": exp1_spectrum,
    "2": exp2_resolution,
    "3": exp3_interpolation,
    "4": exp4_weak_fundamental,
    "5": exp5_noise,
    "6": exp6_recordings,
    "7": exp7_tracker,
}


def run(name: str) -> None:
    func = EXPERIMENTS[name]
    print(f"[{name}] {func.__name__}: {func.__doc__.splitlines()[0]}")
    func()


if __name__ == "__main__":
    names = sys.argv[1:] or list(EXPERIMENTS)
    for name in names:
        if name not in EXPERIMENTS:
            sys.exit(f"Unknown experiment {name!r}; choose from {', '.join(EXPERIMENTS)}")
        run(name)
