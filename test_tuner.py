"""Tests for tuner.py: spectrum, the three pitch estimators and the frame-by-frame tuner.

Run:  python -m pytest -v
Every test uses synthetic notes of KNOWN frequency (generator.py), so the correct
answer is known exactly. Random numbers use fixed seeds.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import generator as g
import tuner as t

FS = g.FS
ROOT = Path(__file__).resolve().parent


def cents_err(f_est, f_true):
    return 1200 * np.log2(f_est / f_true)


# =====================================================================
# spectrum / helpers
# =====================================================================
def test_spectrum_bin_spacing_is_fs_over_n():
    x = g.generate_note(300.0, 0.5)
    freqs, mag = t.spectrum(x, FS)
    assert len(freqs) == len(mag) == len(x) // 2 + 1
    assert np.diff(freqs) == pytest.approx(FS / len(x))           # 1/T, no zero padding
    assert freqs[0] == 0 and freqs[-1] == pytest.approx(FS / 2)


def test_spectrum_peak_at_tone_frequency():
    x = g.generate_note(1000.0, 1.0)                              # exactly on a bin
    freqs, mag = t.spectrum(x, FS)
    assert freqs[np.argmax(mag)] == pytest.approx(1000.0, abs=1.0)


def test_bin_range_limits():
    kmin, kmax = t._bin_range(n_bins=22051, n=44100, fs=FS, fmin=70, fmax=2000)
    assert (kmin, kmax) == (70, 2000)
    assert t._bin_range(100, 200, FS, 0.0, 1e9)[1] == 99          # clipped to the spectrum


def test_bin_range_too_short_frame_raises():
    with pytest.raises(ValueError):
        t._bin_range(n_bins=11, n=20, fs=FS, fmin=70, fmax=2000)


def test_vertex_exact_for_a_parabola():
    k = np.arange(10)
    logmag = -(k - 4.3) ** 2                                      # vertex at 4.3
    assert t._vertex(logmag, 4) == pytest.approx(4.3)


def test_vertex_edge_and_non_peak_return_k():
    flat = np.zeros(10)
    assert t._vertex(flat, 5) == 5.0                              # flat parabola
    assert t._vertex(np.arange(10.0), 5) == 5.0                   # straight line (den = 0)
    assert t._vertex(np.array([0., 2., 3.]), 1) == 1.0            # curved but rising: not a maximum
    assert t._vertex(np.arange(10.0), 0) == 0.0                   # no left neighbour
    assert t._vertex(np.arange(10.0), 9) == 9.0                   # no right neighbour


# =====================================================================
# plain FFT: resolution limit fs/N
# =====================================================================
@pytest.mark.parametrize("note", g.GUITAR_STRINGS)
def test_peak_freq_error_within_bin_spacing(note):
    dur = 1.0
    x = g.generate_note(note, dur, detune_cents=13)
    f_true = g.detune(g.note_to_freq(note), 13)
    assert abs(t.peak_freq(x, FS) - f_true) <= 1 / dur / 2 + 1e-9   # at most half a bin


def test_plain_fft_cannot_resolve_1_cent_on_low_e_with_1s_frame():
    """Report item 4: 1 cent at E2 = 0.048 Hz but the bins are 1 Hz apart."""
    f_true = g.detune(g.note_to_freq("E2"), 3)
    err = abs(cents_err(t.peak_freq(g.generate_note(f_true, 1.0), FS), f_true))
    assert err > 1.0                                               # worse than 1 cent
    assert abs(g.detune(82.41, 1) - 82.41) == pytest.approx(0.0476, abs=1e-3)


def test_plain_fft_longer_frame_is_better():
    f_true = 82.6                                                  # 0.4 Hz off a 1 Hz bin, 0.1 Hz off a 0.25 Hz bin
    e1 = abs(t.peak_freq(g.generate_note(f_true, 1.0), FS) - f_true)
    e4 = abs(t.peak_freq(g.generate_note(f_true, 4.0), FS) - f_true)
    assert e4 < e1
    for T in (1.0, 4.0):                                           # worst case over a sweep: half a bin, 1/(2T)
        worst = max(abs(t.peak_freq(g.generate_note(f, T), FS) - f) for f in np.arange(82.0, 84.0, 0.05))
        assert worst <= 1 / (2 * T) + 1e-9


def test_search_range_is_respected():
    x = g.generate_note(60.0, 1.0)                                 # below FMIN = 70 Hz
    assert t.peak_freq(x, FS) >= t.FMIN


# =====================================================================
# parabolic interpolation
# =====================================================================
@pytest.mark.parametrize("note", g.GUITAR_STRINGS)
@pytest.mark.parametrize("cents", [-40, -17, -3, 0, 5, 23, 45])
def test_interp_within_one_cent_clean(note, cents):
    f_true = g.detune(g.note_to_freq(note), cents)
    x = g.generate_note(f_true, 1.0)
    assert abs(cents_err(t.peak_freq_interp(x, FS), f_true)) < 1.0


def test_interp_beats_plain_fft():
    rng = np.random.default_rng(0)
    plain, interp = [], []
    for f in rng.uniform(80, 400, 40):
        x = g.generate_note(float(f), 1.0)
        plain.append(abs(cents_err(t.peak_freq(x, FS), f)))
        interp.append(abs(cents_err(t.peak_freq_interp(x, FS), f)))
    assert np.mean(interp) < 0.2 * np.mean(plain)


def test_interp_works_for_other_sampling_rate():
    fs = 48000
    x = g.generate_note(220.0, 1.0, fs=fs)
    assert abs(cents_err(t.peak_freq_interp(x, fs), 220.0)) < 1.0


def test_interp_short_frame_still_reasonable():
    x = g.generate_note(440.0, 0.1)
    assert abs(cents_err(t.peak_freq_interp(x, FS), 440.0)) < 5.0


def test_interp_low_e_short_frame_within_two_cents():
    """Real tuner condition: E2 with 0.2 s frames (5 Hz bins), sweep of detunings."""
    worst = 0.0
    for c in range(-50, 51):
        f_true = g.detune(g.note_to_freq("E2"), c)
        x = g.generate_note(f_true, 0.2)
        worst = max(worst, abs(cents_err(t.peak_freq_interp(x, FS), f_true)))
    assert worst < 2.0                                             # measured about 1.7 cents


def test_interp_noise_20db():
    rng = np.random.default_rng(1)
    errs = [abs(cents_err(t.peak_freq_interp(
        g.generate_note("A2", 1.0, noise_snr_db=20, rng=rng), FS), 110.0)) for _ in range(20)]
    assert np.median(errs) < 2.0


# =====================================================================
# HPS and weak / missing fundamental
# =====================================================================
HARM = (1.0, 0.6, 0.4, 0.3)


@pytest.mark.parametrize("note", g.GUITAR_STRINGS)
def test_hps_normal_note(note):
    f_true = g.note_to_freq(note)
    x = g.generate_note(note, 1.0, harmonics=HARM)
    assert abs(cents_err(t.hps_freq(x, FS), f_true)) < 2.0


@pytest.mark.parametrize("note", g.GUITAR_STRINGS)
def test_hps_missing_fundamental(note):
    """The plain FFT finds a harmonic; HPS still returns the true f0."""
    f_true = g.note_to_freq(note)
    x = g.generate_note(note, 1.0, harmonics=(0.0, 1.0, 0.7, 0.5))
    assert abs(cents_err(t.hps_freq(x, FS), f_true)) < 3.0


def test_plain_fft_fails_on_missing_fundamental():
    x = g.generate_note("A2", 1.0, harmonics=(0.0, 1.0, 0.5))
    assert t.peak_freq(x, FS) == pytest.approx(220.0, abs=1.0)     # octave error
    assert t.hps_freq(x, FS) == pytest.approx(110.0, abs=0.5)


@pytest.mark.parametrize("a1", [0.3, 0.1, 0.05])
def test_hps_weak_fundamental(a1):
    x = g.generate_note("E2", 1.0, harmonics=(a1, 1.0, 0.8, 0.6))
    assert abs(cents_err(t.hps_freq(x, FS), g.note_to_freq("E2"))) < 3.0


def test_hps_pure_sine_returns_the_sine_frequency():
    x = g.generate_note(330.0, 1.0)
    assert t.hps_freq(x, FS) == pytest.approx(330.0, abs=0.3)


def test_hps_detuned_notes_keep_the_cent_error():
    for cents in (-30, -8, 12, 35):
        f_true = g.detune(g.note_to_freq("A2"), cents)
        x = g.generate_note(f_true, 1.0, harmonics=HARM)
        assert abs(cents_err(t.hps_freq(x, FS), f_true)) < 2.0


def test_hps_with_noise_10db():
    rng = np.random.default_rng(2)
    ok = 0
    for _ in range(30):
        x = g.generate_note("A2", 1.0, harmonics=HARM, noise_snr_db=10, rng=rng)
        ok += abs(cents_err(t.hps_freq(x, FS), 110.0)) < 10
    assert ok >= 28


def test_hps_score_shape_and_peak_position():
    x = g.generate_note(200.0, 1.0, harmonics=HARM)
    _, mag = t.spectrum(x, FS)
    score = t.hps_score(mag, 3)
    assert len(score) == (len(mag) - 1) // 3 + 1
    assert abs(int(np.argmax(score[70:2001])) + 70 - 200) <= 1


@pytest.mark.parametrize("method", ["fft", "interp", "hps"])
def test_too_short_frame_raises_clear_error(method):
    x = g.generate_note(440.0, 20 / FS)                            # 20 samples: bins 2205 Hz apart, none in 70-2000 Hz
    with pytest.raises(ValueError, match="frame too short"):
        t.estimate(x, FS, method)


def test_hps_falls_back_to_interp_when_range_above_hps_bins():
    # HPS with H = 3 only has bins up to fs/6 = 7350 Hz; fmin = 8000 leaves none -> peak_freq_interp
    x = g.generate_note(9000.0, 0.2)
    assert t.hps_freq(x, FS, fmin=8000, fmax=10000) == t.peak_freq_interp(x, FS, fmin=8000, fmax=10000)


def test_hps_result_always_inside_search_range():
    rng = np.random.default_rng(3)
    for _ in range(10):
        x = rng.normal(size=FS // 2)                                # pure noise
        assert t.FMIN <= t.hps_freq(x, FS) <= t.FMAX


# =====================================================================
# dispatcher
# =====================================================================
def test_estimate_dispatch_matches_direct_calls():
    x = g.generate_note(150.0, 1.0, harmonics=HARM)
    assert t.estimate(x, FS, "fft") == t.peak_freq(x, FS)
    assert t.estimate(x, FS, "interp") == t.peak_freq_interp(x, FS)
    assert t.estimate(x, FS, "hps") == t.hps_freq(x, FS)
    assert t.estimate(x, FS) == t.peak_freq_interp(x, FS)         # default


def test_estimate_unknown_method():
    with pytest.raises(ValueError, match="Unknown method"):
        t.estimate(np.zeros(100), FS, "magic")


def test_estimate_passes_kwargs():
    x = g.generate_note(150.0, 1.0)
    with pytest.raises(ValueError):                                # fmin > fmax: no bin in range
        t.estimate(x, FS, "fft", fmin=3000, fmax=100)


# =====================================================================
# frame-by-frame tuner
# =====================================================================
def test_track_empty_and_bad_arguments():
    assert t.track(np.zeros(0), FS) == []
    for kw in (dict(frame=0), dict(hop=0), dict(frame=-1)):
        with pytest.raises(ValueError):
            t.track(np.ones(1000), FS, **kw)


def test_track_all_zero_signal_is_silent():
    rows = t.track(np.zeros(FS), FS)
    assert rows and all(r[1] is None for r in rows)


def test_track_dc_offset_is_ignored():
    x = np.full(FS, 0.5)
    assert all(r[1] is None for r in t.track(x, FS))


def test_track_single_note_every_frame_correct():
    x = g.generate_note("A2", 2.0, harmonics=HARM, detune_cents=10)
    rows = t.track(x, FS, frame=0.2, hop=0.05)
    assert len(rows) == (len(x) - int(0.2 * FS)) // int(0.05 * FS) + 1
    for _, f, note, cents in rows:
        assert note == "A2" and cents == pytest.approx(10, abs=3)


def test_track_frame_times_are_frame_centres():
    rows = t.track(g.generate_note("A2", 1.0), FS, frame=0.2, hop=0.1)
    assert rows[0][0] == pytest.approx(0.1)
    assert np.diff([r[0] for r in rows]) == pytest.approx(0.1)


def test_track_signal_shorter_than_frame_gives_one_frame():
    x = g.generate_note("A3", 0.1)
    rows = t.track(x, FS, frame=0.5)
    assert len(rows) == 1 and rows[0][2] == "A3"


def test_track_melody_follows_ground_truth():
    notes = [("E2", 0.8), ("A2", 0.8), ("D3", 0.8), ("G3", 0.8)]
    x, truth = g.generate_melody(notes, gap=0.2, harmonics=HARM, noise_snr_db=30,
                                 rng=np.random.default_rng(4))
    rows = t.track(x, FS, frame=0.2, hop=0.05)
    voiced = 0
    for tc, f, note, _ in rows:
        true = [f0 for a, b, f0 in truth if a <= tc <= b]
        if f is None:
            continue
        voiced += 1
        assert true, f"voiced frame at {tc:.2f} s inside a gap"
        assert abs(cents_err(f, true[0])) < 10
    assert voiced > 20


def test_track_gaps_are_silent_and_transitions_dropped():
    notes = [("A2", 0.8), ("E3", 0.8)]                              # note 0-0.8 s, gap, note 1.2-2.0 s
    x, truth = g.generate_melody(notes, gap=0.4, harmonics=HARM)
    rows = t.track(x, FS, frame=0.2, hop=0.05)
    for tc, f, *_ in rows:
        in_note = tc <= 0.8 + 1e-9 or tc >= 1.2 - 1e-9
        if not in_note:                                              # centre inside the gap
            assert f is None
    by_time = {round(r[0], 2): r[1] for r in rows}
    assert by_time[0.8] is None and by_time[1.2] is None            # frames centred on a note edge:
    assert by_time[0.4] is not None and by_time[1.6] is not None    # half note / half silence, dropped


def test_track_without_gap_detects_note_change():
    x, _ = g.generate_melody([("A2", 1.0), ("E3", 1.0)], harmonics=HARM)
    names = {r[2] for r in t.track(x, FS) if r[2]}
    assert {"A2", "E3"} <= names


def test_track_background_noise_between_notes_not_read_as_notes():
    rng = np.random.default_rng(5)
    note = g.generate_note("A2", 1.0, harmonics=HARM)
    quiet = rng.normal(0, 0.01, FS)                                # room noise, ~ -35 dB re note: above -40 dB,
                                                                   # so only the noise-based threshold removes it
    x = np.concatenate([quiet, note, quiet])
    rows = t.track(x, FS)
    for tc, f, *_ in rows:
        if tc < 0.9 or tc > 2.1:
            assert f is None


def test_track_methods_agree_on_clean_note():
    x = g.generate_note("D3", 1.0, harmonics=HARM)
    res = {m: [r[1] for r in t.track(x, FS, method=m) if r[1]] for m in ("fft", "interp", "hps")}
    for m in res:
        assert res[m], m
    assert np.median(res["interp"]) == pytest.approx(np.median(res["hps"]), abs=0.2)
    assert np.median(res["fft"]) == pytest.approx(np.median(res["interp"]), abs=5.0)


def test_track_stricter_silence_threshold_drops_decaying_tail():
    x = g.generate_note("A2", 2.0, harmonics=HARM, decay=0.3)
    loose = sum(r[1] is not None for r in t.track(x, FS, silence_db=-60))
    strict = sum(r[1] is not None for r in t.track(x, FS, silence_db=-10))
    assert strict < loose


def test_track_works_at_48khz():
    fs = 48000
    x = g.generate_note("A2", 1.0, fs=fs, harmonics=HARM)
    rows = t.track(x, fs)
    assert all(r[2] == "A2" for r in rows if r[1] is not None) and any(r[1] for r in rows)


# =====================================================================
# note_runs
# =====================================================================
def test_note_runs_groups_and_filters_short_runs():
    rows = [(0.0, 82.4, "E2", 0.0), (0.1, 82.5, "E2", 1.0), (0.2, 82.3, "E2", -1.0),
            (0.3, None, None, None),
            (0.4, 110.0, "A2", 0.0),                                # run of 1: ignored
            (0.5, None, None, None)]
    runs = t.note_runs(rows)
    assert len(runs) == 1
    name, t0, t1, f_med, cents, n = runs[0]
    assert (name, t0, t1, n) == ("E2", 0.0, 0.2, 3)
    assert f_med == pytest.approx(82.4)


def test_note_runs_recomputes_cents_from_median():
    f = g.detune(110.0, 20)
    rows = [(i * 0.05, f, "A2", 99.0) for i in range(5)]           # stored cents are wrong on purpose
    assert t.note_runs(rows)[0][4] == pytest.approx(20, abs=1e-6)


def test_note_runs_empty_and_min_frames():
    assert t.note_runs([]) == []
    rows = [(0.0, 110.0, "A2", 0.0), (0.1, 110.0, "A2", 0.0)]
    assert t.note_runs(rows) == []
    assert len(t.note_runs(rows, min_frames=2)) == 1


def test_note_runs_same_note_split_by_silence_gives_two_runs():
    rows = [(0.0, 110.0, "A2", 0), (0.1, 110.0, "A2", 0), (0.2, 110.0, "A2", 0),
            (0.3, None, None, None),
            (0.4, 110.0, "A2", 0), (0.5, 110.0, "A2", 0), (0.6, 110.0, "A2", 0)]
    # A silent frame ends a run: the same note before and after a pause gives TWO runs.
    runs = t.note_runs(rows)
    assert [(r[0], r[1], r[2]) for r in runs] == [("A2", 0.0, 0.2), ("A2", 0.4, 0.6)]


# =====================================================================
# end-to-end: command line program
# =====================================================================
def _run_cli(path, *args):
    return subprocess.run([sys.executable, str(ROOT / "tuner.py"), str(path), *args],
                          capture_output=True, text=True, cwd=ROOT, timeout=60)


def test_cli_end_to_end(tmp_path):
    x, _ = g.generate_melody([("E2", 1.0), ("A2", 1.0)], gap=0.3, harmonics=HARM, detune_cents=5)
    g.save_wav(tmp_path / "m.wav", x)
    r = _run_cli(tmp_path / "m.wav", "--method", "interp", "--frame", "0.5")
    assert r.returncode == 0, r.stderr
    assert "Summary" in r.stdout and "E2" in r.stdout and "A2" in r.stdout
    assert "--" in r.stdout                                          # gap reported as silence


def test_cli_silence_file_reports_no_stable_note(tmp_path):
    g.save_wav(tmp_path / "z.wav", np.zeros(FS))
    r = _run_cli(tmp_path / "z.wav")
    assert r.returncode == 0 and "no stable note found" in r.stdout


def test_cli_rejects_bad_options(tmp_path):
    g.save_wav(tmp_path / "a.wav", g.generate_note("A3", 0.5))
    assert _run_cli(tmp_path / "a.wav", "--method", "xyz").returncode == 2
    assert _run_cli(tmp_path / "a.wav", "--frame", "-1").returncode == 2
    r = _run_cli(tmp_path / "missing.wav")
    assert r.returncode == 2 and "file not found" in r.stderr


def test_cli_clear_errors_for_wrong_files(tmp_path):
    (tmp_path / "song.mp3").write_bytes(b"ID3" + bytes(100))
    r = _run_cli(tmp_path / "song.mp3")                               # wrong suffix
    assert r.returncode == 2 and "not a WAV" in r.stderr
    (tmp_path / "fake.wav").write_bytes(b"ID3" + bytes(100))          # MP3 bytes renamed to .wav
    r = _run_cli(tmp_path / "fake.wav")
    assert r.returncode == 2 and "could not read" in r.stderr
    r = _run_cli(tmp_path)                                            # a folder
    assert r.returncode == 2 and "is a folder" in r.stderr


def test_cli_unquoted_path_with_spaces_works(tmp_path):
    path = tmp_path / "my song.wav"
    g.save_wav(path, g.generate_note("A2", 1.0, harmonics=HARM))
    # the shell would split an unquoted path into several words: pass them separately
    r = subprocess.run([sys.executable, str(ROOT / "tuner.py"), *str(path).split(" ")],
                       capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "A2" in r.stdout
