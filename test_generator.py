"""Tests for generator.py (note <-> frequency conversion, synthetic notes, WAV I/O)."""

import warnings

import numpy as np
import pytest

import generator as g


# ---------------- note <-> frequency ----------------
@pytest.mark.parametrize("name, freq", [
    ("A4", 440.0), ("C4", 261.6256), ("E2", 82.4069), ("A2", 110.0),
    ("D3", 146.8324), ("G3", 195.9977), ("B3", 246.9417), ("E4", 329.6276),
])
def test_note_to_freq_known_values(name, freq):
    assert g.note_to_freq(name) == pytest.approx(freq, rel=1e-5)


@pytest.mark.parametrize("name, midi", [("A4", 69), ("C4", 60), ("C#3", 49), ("Bb3", 58), ("C-1", 0)])
def test_note_to_midi(name, midi):
    assert g.note_to_midi(name) == midi


@pytest.mark.parametrize("bad", ["", "A", "H4", "a4", "E#4", "Cb4", "A#", "4A", None, 440])
def test_invalid_note_names_raise(bad):
    with pytest.raises(ValueError):
        g.note_to_midi(bad)


def test_midi_name_round_trip():
    for midi in range(24, 108):
        assert g.note_to_midi(g.midi_to_name(midi)) == midi


def test_flats_equal_sharps():
    assert g.note_to_freq("Bb3") == pytest.approx(g.note_to_freq("A#3"))


def test_semitone_ratio_and_octave():
    assert g.note_to_freq("A#4") / g.note_to_freq("A4") == pytest.approx(2 ** (1 / 12))
    assert g.note_to_freq("A5") == pytest.approx(2 * g.note_to_freq("A4"))


def test_freq_to_note_exact_and_detuned():
    assert g.freq_to_note(440.0) == ("A4", pytest.approx(0.0, abs=1e-9))
    name, cents = g.freq_to_note(83.0)                 # example from the docstring
    assert name == "E2" and cents == pytest.approx(12.4, abs=0.1)


@pytest.mark.parametrize("cents", [-49, -25, -7, 0, 7, 25, 49])
def test_detune_freq_to_note_round_trip(cents):
    name, c = g.freq_to_note(g.detune(g.note_to_freq("E2"), cents))
    assert name == "E2" and c == pytest.approx(cents, abs=1e-6)


def test_one_cent_definition():
    assert g.detune(440.0, 1200) == pytest.approx(880.0)
    assert g.detune(440.0, 100) == pytest.approx(g.note_to_freq("A#4"))


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
def test_freq_to_note_invalid(bad):
    with pytest.raises(ValueError):
        g.freq_to_note(bad)


# ---------------- signal generation ----------------
def test_generate_note_length_peak_and_frequency():
    x = g.generate_note("A4", 1.0)
    assert len(x) == g.FS
    assert np.max(np.abs(x)) == pytest.approx(0.8)
    X = np.abs(np.fft.rfft(x))
    assert np.argmax(X) * g.FS / len(x) == pytest.approx(440.0, abs=1.0)


def test_generate_note_missing_fundamental_has_no_energy_at_f0():
    x = g.generate_note(200.0, 1.0, harmonics=(0.0, 1.0, 1.0))
    X = np.abs(np.fft.rfft(x))
    assert X[200] < 1e-6 * X.max()
    assert X[400] > 0.4 * X.max()


def test_generate_note_skips_harmonics_above_nyquist():
    x = g.generate_note(10000.0, 0.1, harmonics=(1.0, 1.0, 1.0))   # 3*f0 = 30 kHz > fs/2 = 22.05 kHz
    X = np.abs(np.fft.rfft(x))                                      # 0.1 s -> bins 10 Hz apart
    assert np.argmax(X) * g.FS / len(x) == pytest.approx(10000.0, abs=20)
    assert X[2000] > 0.5 * X.max()                                  # 2nd harmonic (20 kHz) is kept
    assert X[1410] < 1e-6 * X.max()                                 # no alias of 30 kHz at 44.1 - 30 = 14.1 kHz


def test_generate_note_decay_envelope():
    x = g.generate_note(200.0, 1.0, decay=0.2)
    assert np.max(np.abs(x[-4410:])) < 0.1 * np.max(np.abs(x[:4410]))


def test_generate_note_noise_snr_and_reproducible():
    clean = g.generate_note("A3", 1.0)
    a = g.generate_note("A3", 1.0, noise_snr_db=10, rng=np.random.default_rng(1))
    b = g.generate_note("A3", 1.0, noise_snr_db=10, rng=np.random.default_rng(1))
    assert np.array_equal(a, b)
    snr = 10 * np.log10(np.mean(clean ** 2) / np.mean((a - clean) ** 2))
    assert snr == pytest.approx(10, abs=0.5)


@pytest.mark.parametrize("kwargs", [
    dict(freq="A4", duration=0), dict(freq="A4", duration=-1), dict(freq=0.0),
    dict(freq=-5.0), dict(freq="A4", harmonics=()), dict(freq="A4", harmonics=(0.0,)),
])
def test_generate_note_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        g.generate_note(**kwargs)


def test_generate_melody_truth_and_silent_gaps():
    x, truth = g.generate_melody([("A3", 0.5), ("E4", 0.25)], gap=0.1, noise_snr_db=20,
                                 rng=np.random.default_rng(0))
    assert len(truth) == 2
    assert truth[0][:2] == pytest.approx((0.0, 0.5))
    assert truth[1][:2] == pytest.approx((0.6, 0.85))
    assert truth[0][2] == pytest.approx(220.0) and truth[1][2] == pytest.approx(g.note_to_freq("E4"))
    assert np.all(x[int(0.5 * g.FS):int(0.6 * g.FS)] == 0)            # gap stays exactly zero
    assert len(x) == round(0.85 * g.FS)


def test_generate_melody_empty_and_detune_in_truth():
    x, truth = g.generate_melody([])
    assert len(x) == 0 and truth == []
    _, truth = g.generate_melody([("A4", 0.2)], detune_cents=1200)
    assert truth[0][2] == pytest.approx(880.0)


# ---------------- WAV I/O ----------------
def test_wav_round_trip(tmp_path):
    x = g.generate_note("A3", 0.5)
    g.save_wav(tmp_path / "sub" / "a.wav", x)
    y, fs = g.load_wav(tmp_path / "sub" / "a.wav")
    assert fs == g.FS and len(y) == len(x)
    assert np.max(np.abs(x - y)) < 1e-4                                # 16-bit quantisation


def test_save_wav_scales_clipping_signal(tmp_path):
    with pytest.warns(UserWarning):
        g.save_wav(tmp_path / "c.wav", 2.0 * np.sin(np.arange(1000) / 10))
    y, _ = g.load_wav(tmp_path / "c.wav")
    assert np.max(np.abs(y)) == pytest.approx(0.99, abs=1e-3)


def test_load_wav_stereo_to_mono(tmp_path):
    from scipy.io import wavfile
    st = np.stack([np.full(100, 8000), np.full(100, -8000)], axis=1).astype(np.int16)
    wavfile.write(tmp_path / "s.wav", 48000, st)
    y, fs = g.load_wav(tmp_path / "s.wav")
    assert fs == 48000 and y.ndim == 1 and np.allclose(y, 0)


@pytest.mark.parametrize("data", [
    np.array([-2**31, 0, 2**30], dtype=np.int32),
    np.array([0, 128, 192], dtype=np.uint8),                         # 8-bit WAV is unsigned, 128 = zero
    np.array([-1.0, 0.0, 0.5], dtype=np.float32),
])
def test_load_wav_other_formats_scaled_to_plus_minus_one(tmp_path, data):
    from scipy.io import wavfile
    wavfile.write(tmp_path / "f.wav", 8000, data)
    y, fs = g.load_wav(tmp_path / "f.wav")
    assert fs == 8000 and y.dtype == np.float64
    assert np.all(np.abs(y) <= 1)
    assert y == pytest.approx([-1.0, 0.0, 0.5])                      # full scale -> -1, zero -> 0, half -> 0.5
