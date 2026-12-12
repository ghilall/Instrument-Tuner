"""Note <-> frequency conversion and synthetic test-signal generation.

Signals and Systems term project, Project 8: A Phone-Based Instrument Tuner.

Equal temperament: f = 440 * 2**(m / 12), m = semitones away from A4.
Tuning error in cents: 1200 * log2(f / f_ref)  (100 cents = 1 semitone).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from scipy.io import wavfile

# ---------------------------------------------------------------------------
# Constants (the only place they are defined)
# ---------------------------------------------------------------------------
FS = 44100                 # default sampling rate [Hz] (phone recordings are 44.1 or 48 kHz)
A4_FREQ = 440.0            # reference pitch [Hz]
A4_MIDI = 69               # MIDI number of A4
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
GUITAR_STRINGS = ("E2", "A2", "D3", "G3", "B3", "E4")   # standard tuning, low to high


# ---------------------------------------------------------------------------
# Note <-> frequency
# ---------------------------------------------------------------------------
def note_to_midi(name: str) -> int:
    """'A4' -> 69, 'C#3' -> 49, 'Bb3' -> 58. ValueError if invalid.

    Upper-case letter, optional '#' or 'b' (Db, Eb, Gb, Ab, Bb), then the octave.
    E#, B#, Fb, Cb and lower-case names are not accepted.
    """
    if not isinstance(name, str) or len(name) < 2:
        raise ValueError(f"Invalid note name: {name!r}")
    i = 2 if len(name) > 2 and name[1] in "#b" else 1
    pitch, octave = name[:i], name[i:]
    pitch = FLATS.get(pitch, pitch)
    if pitch not in NOTE_NAMES or not octave.lstrip("-").isdigit():
        raise ValueError(f"Invalid note name: {name!r}")
    return 12 * (int(octave) + 1) + NOTE_NAMES.index(pitch)


def midi_to_name(midi: int) -> str:
    """69 -> 'A4' (sharps are used for black keys)."""
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def note_to_freq(name: str) -> float:
    """Frequency of a note in equal temperament: f = 440 * 2**((midi - 69) / 12)."""
    return A4_FREQ * 2 ** ((note_to_midi(name) - A4_MIDI) / 12)


def freq_to_note(freq: float) -> tuple[str, float]:
    """Nearest note name and the error in cents (range -50..+50).

    83.0 Hz -> ('E2', +12.4): 12.4 cents sharp of E2 (82.41 Hz).
    Exactly half-way between two notes, either neighbour (+50 or -50) may be returned.
    """
    if not (freq > 0 and np.isfinite(freq)):
        raise ValueError(f"Frequency must be positive, got {freq!r}")
    midi_float = A4_MIDI + 12 * np.log2(freq / A4_FREQ)
    midi = int(round(midi_float))
    cents = 100 * (midi_float - midi)          # = 1200 * log2(freq / f_nearest_note)
    return midi_to_name(midi), float(cents)


def detune(freq: float, cents: float) -> float:
    """Shift a frequency by a number of cents: f * 2**(cents / 1200)."""
    return freq * 2 ** (cents / 1200)


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------
def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise so that SNR = mean(x**2) / noise_power = 10**(snr_db/10)."""
    x = np.asarray(x, dtype=np.float64)
    noise_power = np.mean(x**2) / 10 ** (snr_db / 10)
    return x + rng.normal(0.0, np.sqrt(noise_power), size=x.shape)


def generate_note(
    freq: float | str,
    duration: float = 1.0,
    fs: int = FS,
    harmonics: tuple[float, ...] = (1.0,),
    detune_cents: float = 0.0,
    decay: float | None = None,
    noise_snr_db: float | None = None,
    amplitude: float = 0.8,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthetic note: x[n] = sum_k a_k cos(2 pi k f0 n / fs) * exp(-n / (decay * fs)) [+ noise].

    freq: Hz or a note name ('E2'); f0 = freq * 2**(detune_cents / 1200).
    harmonics: amplitudes a_1, a_2, ... (a_1 = 0 -> missing fundamental).
    noise_snr_db: SNR over the whole note; with decay, the end of the note has a lower
    local SNR. Pass rng (np.random.default_rng(seed)) for reproducible noise.
    decay: time constant [s] of the envelope exp(-t / decay); None = no decay.
    The clean note is scaled to max |x| = amplitude, then noise is added.
    """
    if isinstance(freq, str):
        freq = note_to_freq(freq)
    if not duration > 0:
        raise ValueError(f"Duration must be positive, got {duration!r}")
    if not freq > 0:
        raise ValueError(f"Frequency must be positive, got {freq!r}")
    if len(harmonics) == 0:
        raise ValueError("harmonics must not be empty")

    f0 = detune(freq, detune_cents)
    n = np.arange(int(round(duration * fs)))
    x = np.zeros(len(n))
    for k, a_k in enumerate(harmonics, start=1):
        # A harmonic at or above Nyquist (fs/2) would alias to the wrong
        # frequency |fs - k*f0|, so it is skipped (a real ADC filters it out).
        if k * f0 >= fs / 2:
            break
        x += a_k * np.cos(2 * np.pi * k * f0 * n / fs)

    if decay is not None:
        x *= np.exp(-n / fs / decay)            # exp(-t / decay) with t = n / fs

    peak = np.max(np.abs(x)) if len(x) else 0.0
    if peak == 0:
        raise ValueError("Signal is all zero (all harmonics zero or above Nyquist)")
    x *= amplitude / peak

    if noise_snr_db is not None:
        x = add_noise(x, noise_snr_db, rng if rng is not None else np.random.default_rng())
    return x


def generate_melody(
    notes: list[tuple[float | str, float]],
    fs: int = FS,
    gap: float = 0.0,
    **note_kwargs,
) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """Concatenate notes [(freq_or_name, duration), ...].

    Returns the signal and the ground truth [(t_start, t_end, f0), ...] in seconds/Hz.
    `gap` seconds of zeros are put between notes (not at the ends). note_kwargs go
    to generate_note, so noise (noise_snr_db) is added to the notes only: the gaps
    stay exactly zero. f0 in the ground truth includes detune_cents.
    """
    silence = np.zeros(int(round(gap * fs)))
    pieces, truth = [], []
    pos = 0                                     # current position [samples]
    for i, (freq, duration) in enumerate(notes):
        if i > 0 and len(silence):
            pieces.append(silence)
            pos += len(silence)
        x = generate_note(freq, duration, fs=fs, **note_kwargs)
        f_hz = note_to_freq(freq) if isinstance(freq, str) else float(freq)
        f0 = detune(f_hz, note_kwargs.get("detune_cents", 0.0))
        truth.append((pos / fs, (pos + len(x)) / fs, f0))
        pieces.append(x)
        pos += len(x)
    signal = np.concatenate(pieces) if pieces else np.zeros(0)
    return signal, truth


def save_wav(path: str | Path, x: np.ndarray, fs: int = FS) -> None:
    """Save as 16-bit PCM WAV; scale down to peak 0.99 (with a warning) if peak > 1."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float64)
    peak = np.max(np.abs(x)) if x.size else 0.0
    if peak > 1:
        warnings.warn(f"Peak {peak:.3f} > 1: signal scaled to peak 0.99 to avoid clipping")
        x = x * (0.99 / peak)
    wavfile.write(path, int(fs), np.round(x * 32767).astype(np.int16))


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Load any PCM/float WAV as (mono float64 signal in [-1, 1], fs)."""
    fs, x = wavfile.read(path)
    if x.dtype == np.int16:
        x = x / 32768.0
    elif x.dtype == np.int32:
        x = x / 2.0**31
    elif x.dtype == np.uint8:
        x = (x - 128.0) / 128.0
    x = x.astype(np.float64)                    # float32/float64 files: values as-is
    if x.ndim > 1:                              # stereo / multichannel -> mono
        x = x.mean(axis=1)
    return x, int(fs)
