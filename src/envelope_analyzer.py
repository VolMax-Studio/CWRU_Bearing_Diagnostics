"""
envelope_analyzer.py — Hilbert Envelope Analysis for Bearing Fault Detection
=============================================================================
Implements the Squared Envelope Spectrum (SES) pipeline for bearing fault
identification from vibration signals.

Pipeline
--------
Raw accelerometer signal [g]
  → Bandpass filter (resonance band isolation)
  → Hilbert transform → instantaneous amplitude (envelope)
  → Squared envelope → power spectrum (SES)
  → Peak detection at BPFO/BPFI/BSF/FTF and harmonics

Why bandpass before Hilbert?
-----------------------------
The Hilbert transform of a wideband signal gives a meaningless envelope.
It only yields the physically meaningful instantaneous amplitude for a
narrowband (analytic) signal. The bandpass filter isolates the resonance
band excited by bearing impacts before computing the envelope.

Resonance band selection
------------------------
Two strategies implemented:
  1. Fixed: user-specified bandpass (e.g. [2 kHz, 5 kHz] for CWRU)
  2. Kurtosis-based: select the 1/3-octave band with maximum kurtosis
     (high kurtosis = impulsive content = bearing excitation)
     Kurtogram principle: Antoni & Randall (2006).

Squared Envelope Spectrum (SES)
---------------------------------
Taking the squared envelope (power) before FFT improves fault detectability:
  SES(f) = |FFT(envelope²)|²
The squared envelope emphasizes impulsive events and linearizes the
demodulation product, so fault frequency harmonics appear as spectral lines
at exactly f_fault, 2*f_fault, etc.

Reference: Antoni, J. (2007). Fast computation of the kurtogram for the
detection of transient faults. Mech. Syst. Signal Process. 21(1), 108–124.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, welch, find_peaks
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class EnvelopeResult:
    """Output of the envelope analysis pipeline for one signal."""
    fault_type: str
    source: str                   # 'cwru_real' or 'cwru_synthetic'
    freqs_hz: np.ndarray          # SES frequency axis [Hz]
    ses_db: np.ndarray            # Squared Envelope Spectrum [dB]
    bandpass_hz: Tuple[float, float]  # Applied bandpass [Hz, Hz]
    kurtosis_raw: float           # Signal kurtosis before bandpass
    kurtosis_filtered: float      # Signal kurtosis after bandpass
    detected_peaks: Dict[str, float]   # {fault_label: frequency [Hz]}
    fault_amplitudes_db: Dict[str, float]  # {fault_label: SES amplitude [dB]}
    rpm: float


def bandpass_filter(
    signal: np.ndarray,
    lowcut: float,
    highcut: float,
    fs: float,
    order: int = 4,
) -> np.ndarray:
    """
    Zero-phase Butterworth bandpass filter.

    Parameters
    ----------
    signal : np.ndarray  Vibration signal [g].
    lowcut : float       Lower cutoff frequency [Hz].
    highcut : float      Upper cutoff frequency [Hz].
    fs : float           Sampling frequency [Hz].
    order : int          Filter order. Default: 4 (8th effective with sosfiltfilt).

    Returns
    -------
    np.ndarray  Bandpass-filtered signal [g].
    """
    nyq = fs / 2.0
    low = lowcut / nyq
    high = highcut / nyq

    if low <= 0 or high >= 1.0:
        raise ValueError(
            f"Bandpass [{lowcut}, {highcut}] Hz exceeds valid range "
            f"for fs={fs} Hz. Nyquist = {nyq} Hz."
        )

    sos = butter(order, [low, high], btype='bandpass', output='sos')
    return sosfiltfilt(sos, signal)


def select_resonance_band(
    signal: np.ndarray,
    fs: float,
    f_min: float = 500.0,
    f_max: float = None,
    n_bands: int = 10,
) -> Tuple[float, float]:
    """
    Select the 1/3-octave frequency band with maximum kurtosis.
    Simplified version of the kurtogram approach (Antoni 2006).

    Parameters
    ----------
    signal : np.ndarray
    fs : float
    f_min : float  Lower search bound [Hz]. Default: 500 Hz.
    f_max : float  Upper search bound [Hz]. Default: fs/2.5.
    n_bands : int  Number of uniformly-spaced bands to test.

    Returns
    -------
    (f_low, f_high) : optimal bandpass frequencies [Hz].

    Notes
    -----
    For CWRU drive-end data, the resonance is typically in [2, 5] kHz.
    The default range 500 Hz to fs/2.5 avoids aliasing artifacts.
    """
    if f_max is None:
        f_max = fs / 2.5

    # Create logarithmically-spaced band centers
    centers = np.logspace(np.log10(f_min), np.log10(f_max * 0.8), n_bands)
    band_width_factor = 1.3  # Each band spans center/factor to center*factor

    best_kurt = -np.inf
    best_band = (f_min, f_min * band_width_factor ** 2)

    for fc in centers:
        f_lo = fc / band_width_factor
        f_hi = min(fc * band_width_factor, fs / 2.1)

        if f_lo <= 0 or f_hi >= fs / 2 or f_hi <= f_lo:
            continue

        try:
            filtered = bandpass_filter(signal, f_lo, f_hi, fs)
            kurt = _kurtosis(filtered)
            if kurt > best_kurt:
                best_kurt = kurt
                best_band = (f_lo, f_hi)
        except Exception:
            continue

    return best_band


def _kurtosis(x: np.ndarray) -> float:
    """Excess kurtosis (Fisher definition): K=0 for Gaussian, K>0 for impulsive."""
    x = x - np.mean(x)
    std = np.std(x)
    if std < 1e-12:
        return 0.0
    return float(np.mean(x**4) / (std**4) - 3.0)


def compute_envelope_spectrum(
    signal: np.ndarray,
    fs: float,
    bandpass_hz: Optional[Tuple[float, float]] = None,
    use_kurtosis_band: bool = True,
    nperseg_s: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float], float, float]:
    """
    Full envelope analysis pipeline: bandpass → Hilbert → SES via Welch.

    Parameters
    ----------
    signal : np.ndarray  Raw vibration signal [g].
    fs : float           Sampling frequency [Hz].
    bandpass_hz : (f_low, f_high) tuple, optional.
        If provided, uses this fixed bandpass.
        If None and use_kurtosis_band=True, auto-selects band.
        Default for CWRU: (2000, 5000) Hz.
    use_kurtosis_band : bool
        Auto-select bandpass via kurtosis maximization if bandpass_hz is None.
    nperseg_s : float
        Welch segment length [seconds]. Longer = finer frequency resolution.
        Default: 1.0 s → Δf = 1 Hz (sufficient to resolve f_ftf ≈ 12 Hz).

    Returns
    -------
    freqs : np.ndarray   Frequency axis [Hz].
    ses   : np.ndarray   Squared Envelope Spectrum [g²/Hz].
    band  : (float, float)   Bandpass frequencies used.
    kurt_raw : float     Kurtosis of raw signal.
    kurt_filt : float    Kurtosis of bandpass-filtered signal.
    """
    kurt_raw = _kurtosis(signal)

    # Determine bandpass band
    if bandpass_hz is not None:
        band = bandpass_hz
    elif use_kurtosis_band:
        band = select_resonance_band(signal, fs)
    else:
        band = (2000.0, 5000.0)  # CWRU default

    # Bandpass filter
    filtered = bandpass_filter(signal, band[0], band[1], fs)
    kurt_filt = _kurtosis(filtered)

    # Hilbert envelope (analytic signal amplitude)
    analytic = hilbert(filtered)
    envelope = np.abs(analytic)

    # Squared envelope
    env_sq = envelope ** 2

    # Remove mean (DC) before SES — DC component masks low-frequency peaks
    env_sq -= np.mean(env_sq)

    # Welch SES
    nperseg = int(nperseg_s * fs)
    nperseg = min(nperseg, len(env_sq))
    freqs, ses = welch(
        env_sq,
        fs=fs,
        window='hann',
        nperseg=nperseg,
        noverlap=nperseg // 2,
        scaling='density',
    )

    return freqs, ses, band, kurt_raw, kurt_filt


def find_fault_peaks(
    freqs: np.ndarray,
    ses: np.ndarray,
    fault_frequencies: Dict[str, float],
    n_harmonics: int = 3,
    search_window_hz: float = 3.0,
    min_prominence_db: float = 3.0,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Search for peaks at bearing fault frequencies and their harmonics.

    Parameters
    ----------
    freqs : np.ndarray   Frequency axis [Hz].
    ses : np.ndarray     SES [g²/Hz].
    fault_frequencies : dict {fault_name: frequency_hz}
        E.g., {'bpfo': 107.4, 'bpfi': 162.2, 'bsf': 70.6, 'ftf': 11.9}.
    n_harmonics : int
        Number of harmonics to check per fault. Default: 3.
    search_window_hz : float
        ±Hz window around target frequency. Default: 3 Hz.
    min_prominence_db : float
        Minimum peak prominence [dB] to count as detected. Default: 3 dB.

    Returns
    -------
    detected : dict {f'{fault}_{harmonic}': detected_freq_hz}
    amplitudes_db : dict {f'{fault}_{harmonic}': peak_amplitude_dB}
    """
    ses_db = 10 * np.log10(np.maximum(ses, 1e-20))
    noise_floor_db = float(np.median(ses_db))

    detected = {}
    amplitudes_db = {}

    for fault_name, f_base in fault_frequencies.items():
        for h in range(1, n_harmonics + 1):
            f_target = f_base * h
            label = f"{fault_name}_h{h}"

            # Search window
            mask = (freqs >= f_target - search_window_hz) & \
                   (freqs <= f_target + search_window_hz)
            if not np.any(mask):
                continue

            local_freqs = freqs[mask]
            local_ses_db = ses_db[mask]

            # Peak detection
            peaks, props = find_peaks(
                local_ses_db,
                prominence=min_prominence_db,
            )

            if len(peaks) == 0:
                # Record noise floor level for this frequency
                amplitudes_db[label] = float(noise_floor_db)
                continue

            best = peaks[np.argmax(local_ses_db[peaks])]
            detected[label] = float(local_freqs[best])
            amplitudes_db[label] = float(local_ses_db[best])

    return detected, amplitudes_db


def analyze_bearing(
    signal,   # BearingSignal
    bandpass_hz: Optional[Tuple[float, float]] = (2000.0, 5000.0),
    nperseg_s: float = 1.0,
    n_harmonics: int = 3,
) -> EnvelopeResult:
    """
    Full envelope analysis pipeline for a BearingSignal.

    Parameters
    ----------
    signal : BearingSignal
    bandpass_hz : (low, high) Hz. None = auto-select via kurtosis.
    nperseg_s : Welch segment length [s].
    n_harmonics : Harmonics to check per fault frequency.

    Returns
    -------
    EnvelopeResult
    """
    from .bearing_params import BEARING_DE

    ff = BEARING_DE.fault_frequencies(signal.rpm)
    fault_freqs_to_check = {k: v for k, v in ff.items() if k != 'fr'}

    freqs, ses, band, kurt_raw, kurt_filt = compute_envelope_spectrum(
        signal.de_time,
        fs=signal.fs,
        bandpass_hz=bandpass_hz,
        use_kurtosis_band=(bandpass_hz is None),
        nperseg_s=nperseg_s,
    )

    ses_db = 10 * np.log10(np.maximum(ses, 1e-20))

    detected, amplitudes = find_fault_peaks(
        freqs, ses, fault_freqs_to_check,
        n_harmonics=n_harmonics,
    )

    return EnvelopeResult(
        fault_type=signal.fault_type,
        source=signal.source,
        freqs_hz=freqs,
        ses_db=ses_db,
        bandpass_hz=band,
        kurtosis_raw=kurt_raw,
        kurtosis_filtered=kurt_filt,
        detected_peaks=detected,
        fault_amplitudes_db=amplitudes,
        rpm=signal.rpm,
    )
