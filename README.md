# Project 8 — A Phone-Based Instrument Tuner

Signals and Systems term project. Finds the fundamental frequency of a recorded
note with the FFT, names the nearest note and gives the tuning error in cents.

## Files

| File | Contents |
|---|---|
| `generator.py` | note ↔ frequency conversion, synthetic test notes of known frequency, WAV I/O |
| `tuner.py` | pitch estimators (plain FFT, parabolic interpolation, Harmonic Product Spectrum) and the frame-by-frame tuner program |
| `experiments.py` | all report experiments; each one writes its figures (PNG) and tables (CSV) to `output/` |
| `recordings/` | phone recordings (WAV, one note per file, note name in the file name) |
| `output/` | generated figures and tables (not in git: run `experiments.py` to recreate them) |

## Setup

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run the tuner on a recording

```
.venv\Scripts\python tuner.py recordings\gitar_E2.wav                 # default method: hps
.venv\Scripts\python tuner.py recordings\gitar_E2.wav --method interp --frame 0.5
.venv\Scripts\python tuner.py recordings\gitar_E2.wav --silence -30   # stricter silence threshold
```

It prints the note and the error in cents for every 0.2 s frame (`--` = silence, or a
frame in which a note starts or ends), then one summary line per stable note.
The tuner works on one note at a time (monophonic); it cannot separate chords.

## Run the experiments

```
.venv\Scripts\python experiments.py        # all experiments (about 30 s)
.venv\Scripts\python experiments.py 2 3    # only experiments 2 and 3
```

| # | Assignment item | Output in `output/` |
|---|---|---|
| 1 | spectrum of a note (harmonics) | `fig1_spectrum.png/.csv` |
| 2 | 4: resolution problem, recording length for 1 cent | `fig2_resolution.png/.csv` |
| 3 | 5: plain FFT vs parabolic interpolation | `fig3_interpolation.png/.csv` |
| 4 | 6: weak / missing fundamental, HPS | `fig4_weak_fundamental.png/.csv`, `fig4b_hps_example.png`, `fig4_per_string.csv` |
| 5 | noise robustness | `fig5_noise.png`, `fig5b_noise_cents.png`, `fig5_noise.csv` |
| 6 | 1, 2, 3, 7 on the real recordings | `recordings_results.csv`, `rec_<file>_spectrum.png`, `rec_<file>_pitch.png` |
| 7 | 7: frame-by-frame tuner on a synthetic recording | `fig7_tracker.png/.csv` |

Results are reproducible: random numbers use a fixed seed.

## Recordings

- WAV only (convert MP3/M4A recordings, e.g. with Audacity). Any sampling rate, mono or stereo.
- One note per file, 5–10 s long; hold the low E string at least 10 s.
- Put the played note in the file name so experiment 6 can check the result:
  `gitar_E2.wav`, `E2_take2.wav`, `gitar-a2.wav` (tokens separated by `_`, `-` or a space).

## Example in Python

```python
import generator as g, tuner as t
x = g.generate_note("E2", 1.0, harmonics=(1, .5, .3), detune_cents=7)
f = t.estimate(x, g.FS, method="interp")
print(g.freq_to_note(f))     # ('E2', ~ +7)
```
