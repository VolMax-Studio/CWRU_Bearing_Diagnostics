# CWRU Bearing Diagnostics

> [!IMPORTANT]
> **Data Access Notice:** Due to licensing restrictions, Case Western Reserve University (CWRU) data files (`.mat` files) are not redistributable and cannot be packaged with this repository. The pipeline defaults to using **CWRU-compatible synthetic signals** modeled on the physical geometry of SKF 6205-2RS bearings to validate pipeline execution. To run the validation on real measurements, you must manually download the `.mat` files from the CWRU Bearing Data Center and place them in the `data/` directory before executing `python3 run_pipeline.py --real-data`.

Bearing fault detection via Squared Envelope Spectrum (SES) on the Case Western Reserve University (CWRU) bearing dataset.

**Two execution modes:**
- **With real CWRU data** (`python3 run_pipeline.py --real-data`): Runs results on actual lab measurements (requires manual download).
- **Without data (default)**: Runs validation using CWRU-compatible synthetic signals built from physical parameters.

---

## Dataset

**Case Western Reserve University Bearing Data Center**  
https://engineering.case.edu/bearingdatacenter/

Real accelerometer measurements from a 2 HP induction motor drive end (SKF 6205-2RS bearing) with EDM-machined faults (0.007", 0.014", 0.021" diameter). Sampling: 12 kHz. Motor loads: 0–3 HP.

**Files used (download manually to `data/` directory):**

| Condition | File | Fault diameter | Load |
|-----------|------|---------------|------|
| Normal | `data/normal/97.mat` | — | 0 HP |
| Inner race | `data/ir_007/105.mat` | 0.007" | 0 HP |
| Outer race | `data/or_007/130.mat` | 0.007" | 0 HP |
| Ball fault | `data/ball_007/118.mat` | 0.007" | 0 HP |

Reference: Smith & Randall (2015), *Mech. Syst. Signal Process.* 64–65, 100–131. DOI: 10.1016/j.ymssp.2015.04.021

---

## Bearing geometry (SKF 6205-2RS, Drive End)

| Parameter | Value |
|-----------|-------|
| Rolling elements | 9 |
| Ball diameter | 7.938 mm (0.3126") |
| Pitch diameter | 39.04 mm (1.537") |
| Contact angle | 0° |

**Fault frequencies at 1797 RPM (0 HP load):**

| Frequency | Value | Formula |
|-----------|-------|---------|
| BPFO (outer race) | **107.36 Hz** | (Nb/2)·f_r·(1 − Bd·cos α/Pd) |
| BPFI (inner race) | **162.19 Hz** | (Nb/2)·f_r·(1 + Bd·cos α/Pd) |
| BSF (ball spin) | **70.57 Hz** | (Pd/2Bd)·f_r·(1 − (Bd/Pd)²) |
| FTF (cage) | **11.93 Hz** | (f_r/2)·(1 − Bd·cos α/Pd) |

Values match Smith & Randall (2015), Table 1 to within ±0.5 Hz.

---

## Pipeline

```
Raw vibration signal [g]  (12 kHz, DE accelerometer)
  → Bandpass filter [2–5 kHz]       isolate housing resonance band
  → Hilbert transform               extract instantaneous amplitude
  → Square envelope                 |h(t)|²  (power demodulation)
  → Remove mean (DC)
  → Welch PSD (Hann, 1s segments)   Squared Envelope Spectrum (SES)
  → Peak detection at BPFO/BPFI/BSF/FTF ± harmonics
```

Why bandpass first? The housing resonance (≈3 kHz for CWRU drive-end housing) is excited by each bearing impact. Isolating this band before Hilbert ensures the envelope captures the impact periodicity, not the wideband structural noise floor.

Why squared envelope? Squaring emphasizes impulsive events and linearizes the demodulation product, making fault harmonics appear as sharp spectral lines.

---

## Quick start

```bash
pip install -r requirements.txt
python3 run_pipeline.py              # synthetic mode (no data needed)
python3 run_pipeline.py --real-data  # real CWRU data (download first)
pytest tests/ -v                     # 17 tests, all pass
```

---

## Synthetic mode (CI / offline)

When real CWRU data is unavailable, the pipeline uses a physics-accurate synthetic signal built from the actual 6205-2RS geometry. Fault impulses are modeled as damped oscillations at the housing resonance (3 kHz, ζ=5%), with realistic random slip jitter (±5% inter-arrival period) and load-zone modulation for inner race faults.

**Synthetic signal is NOT a substitute for real data validation.** Use `--real-data` for any result you plan to report.

---

## Domain connection

Same non-intrusive monitoring principle as NILM and MCSA: extract machine state from a single sensor (here: one accelerometer) without opening the machine or attaching sensors to rotating parts. The SES pipeline is directly implementable on embedded hardware (STM32G4) with fixed-point FFT — the complete signal chain fits in MCU flash with <50µs per analysis window at 100 Hz update rate.

## License

MIT
