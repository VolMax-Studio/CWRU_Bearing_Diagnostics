"""
cwru_loader.py — CWRU Dataset Loader
======================================
Loads real CWRU .mat files when available. Generates a CWRU-compatible
synthetic signal (physically accurate bearing parameters, documented SNR)
when real data is absent — for CI testing and offline pipeline validation.

CWRU Dataset
------------
Case Western Reserve University Bearing Data Center.
https://engineering.case.edu/bearingdatacenter/

Download the .mat files manually and place in the data/ directory:
  data/normal/97.mat     — Baseline, 0 HP load
  data/ir_007/105.mat    — Inner race, 0.007" fault, 0 HP
  data/or_007/130.mat    — Outer race, 0.007" fault, 0 HP, @6 o'clock
  data/ball_007/118.mat  — Ball fault, 0.007" fault, 0 HP

File naming convention and download page:
https://engineering.case.edu/bearingdatacenter/download-data-file

.mat file structure (all files):
  DE_time : ndarray (N, 1)  — Drive end accelerometer [g], 12 kHz
  FE_time : ndarray (N, 1)  — Fan end accelerometer [g], 12 kHz
  BA_time : ndarray (N, 1)  — Base accelerometer [g] (not always present)
  RPM     : scalar          — Measured shaft speed [RPM]

Fault conditions used in this pipeline
---------------------------------------
  Normal   : No fault, 0 HP load → 1797 RPM
  Inner    : 0.007" diameter EDM fault on inner race
  Outer    : 0.007" diameter EDM fault on outer race (@ 6 o'clock position)
  Ball     : 0.007" diameter EDM fault on rolling element

These correspond to incipient (early-stage) faults — the hardest case to detect.
The 0.014" and 0.021" faults are more severe and easier to detect.

Reference: Smith & Randall, Mech. Syst. Signal Process. 64–65 (2015), 100–131.
"""

import numpy as np
import os
from dataclasses import dataclass
from typing import Optional, Literal
from pathlib import Path

from .bearing_params import BEARING_DE, CWRU_RPM, FS_12K


@dataclass
class BearingSignal:
    """Container for one CWRU recording."""
    de_time: np.ndarray      # Drive end acceleration [g]
    fs: float                # Sampling frequency [Hz]
    rpm: float               # Shaft speed [RPM]
    fault_type: str          # 'normal', 'inner', 'outer', 'ball'
    fault_diameter_in: float # Fault size [inches], 0.0 for normal
    load_hp: int             # Motor load [HP]
    source: str              # 'cwru_real' or 'cwru_synthetic'
    metadata: dict


FaultType = Literal['normal', 'inner', 'outer', 'ball']


def load_cwru_mat(
    filepath: str,
    fault_type: FaultType = 'normal',
    fault_diameter_in: float = 0.0,
    load_hp: int = 0,
) -> BearingSignal:
    """
    Load a real CWRU .mat file.

    Parameters
    ----------
    filepath : str
        Path to the .mat file (e.g., 'data/normal/97.mat').
    fault_type : str
        'normal', 'inner', 'outer', or 'ball'.
    fault_diameter_in : float
        Fault diameter in inches (0.007, 0.014, or 0.021).
    load_hp : int
        Motor load in HP (0, 1, 2, or 3).

    Returns
    -------
    BearingSignal

    Raises
    ------
    FileNotFoundError if the .mat file does not exist.
    KeyError if expected variables (DE_time) are missing.
    """
    from scipy.io import loadmat

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"CWRU file not found: {filepath}\n"
            f"Download from: https://engineering.case.edu/bearingdatacenter/download-data-file\n"
            f"Or use generate_cwru_synthetic() for a physics-based test signal."
        )

    mat = loadmat(filepath)

    # Find DE_time key (CWRU files use inconsistent key naming: DE_time, X097_DE_time, etc.)
    de_key = _find_mat_key(mat, 'DE_time')
    if de_key is None:
        raise KeyError(
            f"Could not find DE_time variable in {filepath}. "
            f"Available keys: {[k for k in mat.keys() if not k.startswith('_')]}"
        )

    de_data = mat[de_key].flatten().astype(np.float64)

    # RPM: may be stored as 'RPM', 'speed', or inferred from load
    rpm = float(CWRU_RPM[load_hp])  # Use nominal; real RPM from mat if available
    for rpm_key in ['RPM', 'speed', 'Speed']:
        if rpm_key in mat:
            try:
                rpm = float(mat[rpm_key].flatten()[0])
            except Exception:
                pass
            break

    return BearingSignal(
        de_time=de_data,
        fs=FS_12K,
        rpm=rpm,
        fault_type=fault_type,
        fault_diameter_in=fault_diameter_in,
        load_hp=load_hp,
        source='cwru_real',
        metadata={'filepath': filepath, 'n_samples': len(de_data)},
    )


def _find_mat_key(mat: dict, suffix: str) -> Optional[str]:
    """Find a .mat variable by suffix (handles CWRU's inconsistent naming)."""
    for key in mat.keys():
        if key.endswith(suffix) and not key.startswith('_'):
            return key
    return None


def generate_cwru_synthetic(
    fault_type: FaultType = 'normal',
    fault_diameter_in: float = 0.007,
    load_hp: int = 0,
    duration_s: float = 3.0,
    fs: float = FS_12K,
    seed: int = 42,
) -> BearingSignal:
    """
    Generate a CWRU-compatible synthetic bearing vibration signal.

    NOT real CWRU data. Physics-accurate simulation using the actual
    CWRU bearing geometry (SKF 6205-2RS) and documented fault amplitude
    ranges from the Smith & Randall (2015) benchmark study.

    Signal model (for faulted bearings):
        x(t) = structural_resonance(t) + fault_impulses(t) + noise(t)

    Structural resonance: damped sinusoid at housing natural frequency
    (≈ 3 kHz for CWRU drive-end housing, well-documented in literature).

    Fault impulses: periodic impacts at fault frequency, amplitude
    modulated by shaft rotation (load zone modulation), with
    random-slip jitter (±5% period variation).

    Amplitude reference for 0.007" fault (from Smith & Randall 2015):
      - Outer race: ~0.05–0.15 g RMS fault component
      - Inner race: ~0.03–0.10 g RMS
      - Ball fault:  ~0.02–0.08 g RMS
    Healthy baseline: ~0.03–0.08 g RMS (structural noise)

    Parameters
    ----------
    fault_type : 'normal', 'inner', 'outer', 'ball'
    fault_diameter_in : float  Fault size [in] — affects amplitude scaling
    load_hp : int              Motor load [HP] — determines shaft speed
    duration_s : float         Signal duration [s]. Default: 3.0
    fs : float                 Sampling frequency [Hz]. Default: 12000
    seed : int                 Random seed for reproducibility

    Returns
    -------
    BearingSignal with source='cwru_synthetic'
    """
    rng = np.random.default_rng(seed)
    rpm = CWRU_RPM[load_hp]
    ff = BEARING_DE.fault_frequencies(rpm)
    t = np.arange(0, duration_s, 1.0 / fs)
    N = len(t)

    # Housing resonance parameters (CWRU drive-end housing)
    F_RES = 3_000.0    # Housing natural frequency [Hz]
    ZETA  = 0.05       # Damping ratio (~5% for steel housing)
    OMEGA_RES = 2 * np.pi * F_RES

    # Amplitude scale factor from fault diameter (larger fault → stronger signal)
    # Empirical: amplitude ∝ fault_diameter^0.5 (Hertzian contact approximation)
    diam_factor = (fault_diameter_in / 0.007) ** 0.5 if fault_diameter_in > 0 else 1.0

    # Baseline structural noise: wideband + shaft harmonics
    noise_floor_g = 0.04
    x = rng.normal(0, noise_floor_g, N)

    # Add shaft harmonics (always present from rotor unbalance)
    for h in range(1, 5):
        amp_shaft = 0.02 / h
        x += amp_shaft * np.sin(2 * np.pi * h * ff['fr'] * t + rng.uniform(0, 2*np.pi))

    if fault_type != 'normal':
        # Select fault frequency
        f_fault_map = {'outer': ff['bpfo'], 'inner': ff['bpfi'], 'ball': ff['bsf']}
        f_fault = f_fault_map[fault_type]
        T_fault = 1.0 / f_fault  # Nominal inter-arrival period [s]

        # Fault amplitude by type and diameter
        amp_map = {'outer': 0.10, 'inner': 0.07, 'ball': 0.05}
        A_fault = amp_map[fault_type] * diam_factor

        # Load zone modulation: inner race fault is AM-modulated at f_r
        # (defect moves in/out of loaded zone). Outer/ball faults are stationary.
        if fault_type == 'inner':
            modulation = 1.0 + 0.5 * np.sin(2 * np.pi * ff['fr'] * t)
        else:
            modulation = np.ones(N)

        # Generate fault impulses with random slip (realistic jitter ≈ ±5%)
        impact_times = []
        t_current = T_fault
        while t_current < duration_s:
            jitter = rng.uniform(-0.05, 0.05) * T_fault
            impact_times.append(t_current + jitter)
            t_current += T_fault

        # Each impact: damped oscillation at housing resonance
        # h(t) = A * exp(-ζ*ω_res*t) * sin(ω_res*t),  t ≥ 0
        decay_samples = int(0.003 * fs)  # 3 ms decay window (typical for steel)
        impulse_template = np.zeros(decay_samples)
        t_imp = np.arange(decay_samples) / fs
        impulse_template = np.exp(-ZETA * OMEGA_RES * t_imp) * np.sin(OMEGA_RES * t_imp)
        impulse_template /= np.max(np.abs(impulse_template) + 1e-12)  # normalize

        for t_imp in impact_times:
            idx = int(t_imp * fs)
            if idx < 0 or idx + decay_samples > N:
                continue
            # Scale by fault amplitude and load zone modulation
            amp = A_fault * float(modulation[min(idx, N-1)])
            x[idx:idx + decay_samples] += amp * impulse_template

    # Final signal: normalize to realistic RMS range (0.05–0.5 g)
    rms = np.sqrt(np.mean(x**2))
    target_rms = 0.25 if fault_type != 'normal' else 0.08
    if rms > 0:
        x *= target_rms / rms

    return BearingSignal(
        de_time=x,
        fs=fs,
        rpm=rpm,
        fault_type=fault_type,
        fault_diameter_in=fault_diameter_in,
        load_hp=load_hp,
        source='cwru_synthetic',
        metadata={
            'fault_frequencies_hz': BEARING_DE.fault_frequencies(rpm),
            'duration_s': duration_s,
            'target_rms_g': target_rms,
            'note': 'Synthetic signal. Use load_cwru_mat() for real CWRU data.',
        },
    )


def load_all_conditions(
    data_dir: str = 'data',
    use_synthetic_fallback: bool = True,
    seed: int = 42,
) -> dict:
    """
    Load all four fault conditions. Falls back to synthetic if real data absent.

    Parameters
    ----------
    data_dir : str
        Root directory where CWRU .mat files are stored.
    use_synthetic_fallback : bool
        If True, generate synthetic data when real files are missing.
    seed : int

    Returns
    -------
    dict {fault_type: BearingSignal}
    """
    # CWRU file mapping: fault_type → (relative_path, fault_diam, load_hp)
    file_map = {
        'normal': (os.path.join(data_dir, 'normal', '97.mat'),   0.0,   0),
        'inner':  (os.path.join(data_dir, 'ir_007', '105.mat'),  0.007, 0),
        'outer':  (os.path.join(data_dir, 'or_007', '130.mat'),  0.007, 0),
        'ball':   (os.path.join(data_dir, 'ball_007', '118.mat'), 0.007, 0),
    }

    result = {}
    for fault_type, (fpath, fdiam, load) in file_map.items():
        try:
            sig = load_cwru_mat(fpath, fault_type=fault_type,
                                fault_diameter_in=fdiam, load_hp=load)
            result[fault_type] = sig
        except FileNotFoundError:
            if use_synthetic_fallback:
                sig = generate_cwru_synthetic(
                    fault_type=fault_type,
                    fault_diameter_in=fdiam,
                    load_hp=load,
                    seed=seed,
                )
                result[fault_type] = sig
            else:
                raise

    return result
