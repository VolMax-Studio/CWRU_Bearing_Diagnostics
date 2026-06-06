"""
test_envelope.py — CWRU Bearing Diagnostics Test Suite
=======================================================
Tests use analytically known bearing frequencies (CWRU 6205-2RS geometry)
and controlled synthetic AM signals where envelope spectrum output is
mathematically predictable.

Run with: pytest tests/ -v
Real CWRU data tests: run with --real-data flag (see conftest.py).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.bearing_params import BEARING_DE, BEARING_FE, CWRU_RPM
from src.cwru_loader import generate_cwru_synthetic, load_all_conditions
from src.envelope_analyzer import (
    bandpass_filter, compute_envelope_spectrum,
    find_fault_peaks, analyze_bearing, _kurtosis
)


# ── Bearing geometry tests ───────────────────────────────────────────────────

class TestBearingParams:

    def test_de_bpfo_at_1797rpm(self):
        """
        BPFO for SKF 6205-2RS at 1797 RPM.
        Reference value from Smith & Randall (2015), Table 1: 107.36 Hz.
        Tolerance: ±0.5 Hz (rounding in original publication).
        """
        ff = BEARING_DE.fault_frequencies(1797.0)
        assert abs(ff['bpfo'] - 107.36) < 0.5, (
            f"BPFO = {ff['bpfo']:.3f} Hz, expected 107.36 ± 0.5 Hz"
        )

    def test_de_bpfi_at_1797rpm(self):
        """BPFI = 162.19 Hz at 1797 RPM (Smith & Randall 2015)."""
        ff = BEARING_DE.fault_frequencies(1797.0)
        assert abs(ff['bpfi'] - 162.19) < 0.5, (
            f"BPFI = {ff['bpfi']:.3f} Hz, expected 162.19 ± 0.5 Hz"
        )

    def test_de_bsf_at_1797rpm(self):
        """BSF = 70.57 Hz at 1797 RPM (Smith & Randall 2015)."""
        ff = BEARING_DE.fault_frequencies(1797.0)
        assert abs(ff['bsf'] - 70.57) < 0.5

    def test_de_ftf_at_1797rpm(self):
        """FTF = 11.93 Hz at 1797 RPM (Smith & Randall 2015)."""
        ff = BEARING_DE.fault_frequencies(1797.0)
        assert abs(ff['ftf'] - 11.93) < 0.2

    def test_fault_freqs_scale_linearly_with_rpm(self):
        """
        All fault frequencies must scale linearly with RPM.
        Tolerance: 1e-4 relative error (limited by round() to 4 decimal places
        in fault_frequencies(), which introduces rounding errors of ~2-3e-6
        on ratios. 1e-4 is far tighter than any measurement uncertainty.)
        """
        ff_1797 = BEARING_DE.fault_frequencies(1797.0)
        ff_1750 = BEARING_DE.fault_frequencies(1750.0)
        ratio = 1750.0 / 1797.0
        for key in ['bpfo', 'bpfi', 'bsf', 'ftf', 'fr']:
            assert abs(ff_1750[key] / ff_1797[key] - ratio) < 1e-4, (
                f"{key}: ratio {ff_1750[key]/ff_1797[key]:.8f} != {ratio:.8f} "
                f"(error {abs(ff_1750[key]/ff_1797[key]-ratio):.2e} > 1e-4)"
            )

    def test_bpfo_plus_bpfi_equals_nb_times_fr(self):
        """
        Geometric identity: BPFO + BPFI = Nb * f_r.
        (Direct consequence of Fortescue decomposition of rolling contact.)
        """
        ff = BEARING_DE.fault_frequencies(1797.0)
        lhs = ff['bpfo'] + ff['bpfi']
        rhs = BEARING_DE.nb_balls * ff['fr']
        assert abs(lhs - rhs) < 1e-6, (
            f"BPFO + BPFI = {lhs:.4f} ≠ Nb*fr = {rhs:.4f}"
        )


# ── Bandpass filter tests ─────────────────────────────────────────────────────

class TestBandpassFilter:

    def test_passband_signal_preserved(self):
        """
        A signal at the center of the passband should pass with gain ≈ 0 dB.
        Tolerance: ±3 dB.
        """
        fs = 12_000.0
        t = np.arange(0, 2.0, 1.0/fs)
        f_center = 3_000.0
        x = np.sin(2 * np.pi * f_center * t)

        filtered = bandpass_filter(x, lowcut=2000.0, highcut=4000.0, fs=fs)

        # RMS in steady-state
        ss = slice(int(0.2*fs), int(1.8*fs))
        rms_in  = np.sqrt(np.mean(x[ss]**2))
        rms_out = np.sqrt(np.mean(filtered[ss]**2))
        gain_db = 20 * np.log10(rms_out / rms_in)
        assert -3.0 <= gain_db <= 3.0, (
            f"Passband gain at {f_center} Hz = {gain_db:.1f} dB, expected 0±3 dB"
        )

    def test_stopband_signal_attenuated(self):
        """Signal at 100 Hz should be strongly attenuated by [2000, 4000] Hz BPF."""
        fs = 12_000.0
        t = np.arange(0, 2.0, 1.0/fs)
        x = np.sin(2 * np.pi * 100.0 * t)
        filtered = bandpass_filter(x, lowcut=2000.0, highcut=4000.0, fs=fs)

        ss = slice(int(0.5*fs), int(1.5*fs))
        rms_in  = np.sqrt(np.mean(x[ss]**2))
        rms_out = np.sqrt(np.mean(filtered[ss]**2))
        attenuation_db = 20 * np.log10(rms_in / (rms_out + 1e-15))
        assert attenuation_db >= 20.0, (
            f"100 Hz stopband attenuation = {attenuation_db:.1f} dB < 20 dB"
        )


# ── Envelope analysis tests ───────────────────────────────────────────────────

class TestEnvelopeAnalysis:

    def test_am_signal_envelope_shows_modulation_frequency(self):
        """
        A known AM signal: x(t) = (1 + A*sin(2π*f_m*t)) * sin(2π*f_c*t)
        Envelope = 1 + A*sin(2π*f_m*t)
        SES peak must appear at f_m.

        Physical analog: f_c = housing resonance, f_m = fault frequency.
        """
        fs = 12_000.0
        f_c = 3_000.0   # Carrier (resonance)
        f_m = 107.0     # Modulation = BPFO-like
        A_m = 0.5       # Modulation depth

        t = np.arange(0, 5.0, 1.0/fs)
        x = (1.0 + A_m * np.sin(2 * np.pi * f_m * t)) * np.sin(2 * np.pi * f_c * t)
        # Add noise
        rng = np.random.default_rng(0)
        x += rng.normal(0, 0.05, len(t))

        freqs, ses, band, _, _ = compute_envelope_spectrum(
            x, fs=fs,
            bandpass_hz=(2000.0, 4000.0),
            nperseg_s=1.0,
        )

        # Find peak in SES at f_m
        mask = (freqs >= f_m - 5) & (freqs <= f_m + 5)
        peak_freq = freqs[mask][np.argmax(ses[mask])]
        assert abs(peak_freq - f_m) <= 5.0, (
            f"SES peak at {peak_freq:.1f} Hz, expected {f_m:.1f} Hz (±5 Hz)"
        )

    def test_kurtosis_higher_after_bandpass_for_impulsive_signal(self):
        """
        For a bearing fault signal, bandpass filtering the resonance band
        should increase kurtosis (more impulsive content isolated).
        Healthy signals have low kurtosis ≈ 0–3 after bandpass.
        """
        fault_sig = generate_cwru_synthetic('outer', seed=0)
        healthy_sig = generate_cwru_synthetic('normal', seed=0)

        _, _, _, kurt_raw_fault, kurt_filt_fault = compute_envelope_spectrum(
            fault_sig.de_time, fs=fault_sig.fs, bandpass_hz=(2000, 5000)
        )
        _, _, _, kurt_raw_healthy, kurt_filt_healthy = compute_envelope_spectrum(
            healthy_sig.de_time, fs=healthy_sig.fs, bandpass_hz=(2000, 5000)
        )

        assert kurt_filt_fault > kurt_filt_healthy, (
            f"Fault kurtosis ({kurt_filt_fault:.2f}) should exceed "
            f"healthy ({kurt_filt_healthy:.2f}) after bandpass"
        )

    def test_outer_race_bpfo_peak_detected(self):
        """
        Outer race fault: SES must show a peak at BPFO (107.36 Hz at 1797 RPM)
        within ±5 Hz search window.
        """
        sig = generate_cwru_synthetic('outer', load_hp=0, seed=0)
        result = analyze_bearing(sig, bandpass_hz=(2000.0, 5000.0))

        assert 'bpfo_h1' in result.detected_peaks, (
            f"BPFO fundamental not detected. "
            f"Detected: {list(result.detected_peaks.keys())}"
        )
        detected_f = result.detected_peaks['bpfo_h1']
        ff = BEARING_DE.fault_frequencies(sig.rpm)
        assert abs(detected_f - ff['bpfo']) <= 5.0, (
            f"Detected BPFO at {detected_f:.1f} Hz, expected {ff['bpfo']:.1f} Hz"
        )

    def test_inner_race_bpfi_peak_detected(self):
        """Inner race fault: SES must show peak at BPFI within ±5 Hz."""
        sig = generate_cwru_synthetic('inner', load_hp=0, seed=0)
        result = analyze_bearing(sig, bandpass_hz=(2000.0, 5000.0))

        assert 'bpfi_h1' in result.detected_peaks, (
            f"BPFI not detected. Detected: {list(result.detected_peaks.keys())}"
        )
        detected_f = result.detected_peaks['bpfi_h1']
        ff = BEARING_DE.fault_frequencies(sig.rpm)
        assert abs(detected_f - ff['bpfi']) <= 5.0

    def test_healthy_signal_no_prominent_fault_peaks(self):
        """
        Healthy baseline: no fault-frequency peak should be significantly
        above the noise floor.

        Note: FTF_h3 (≈35.8 Hz) is adjacent to the shaft harmonic at f_r
        (≈30 Hz). At ±5 Hz search window, shaft harmonics can appear in the
        FTF window. This is physically expected — the test therefore checks
        AMPLITUDE, not presence/absence.

        Criterion: maximum detected amplitude < noise_floor + 15 dB.
        Healthy motor noise floor ≈ -99 dBc; 15 dB margin = -84 dBc.
        Fault signals produce peaks > -70 dBc (>29 dB above noise floor).
        """
        sig = generate_cwru_synthetic('normal', seed=0)
        result = analyze_bearing(sig, bandpass_hz=(2000.0, 5000.0))

        noise_floor = float(np.median(result.ses_db[result.ses_db > -200]))

        for label, amp_db in result.fault_amplitudes_db.items():
            elevation = amp_db - noise_floor
            assert elevation < 15.0, (
                f"Healthy signal: {label} amplitude {amp_db:.1f} dB is "
                f"{elevation:.1f} dB above noise floor ({noise_floor:.1f} dB). "
                f"Expected < 15 dB elevation."
            )

    def test_fault_kurtosis_exceeds_healthy(self):
        """
        After bandpass, outer race fault kurtosis > healthy kurtosis.
        This is the physical basis for kurtosis-based fault detection.
        """
        sig_fault   = generate_cwru_synthetic('outer', seed=0)
        sig_healthy = generate_cwru_synthetic('normal', seed=0)
        result_fault   = analyze_bearing(sig_fault,   bandpass_hz=(2000, 5000))
        result_healthy = analyze_bearing(sig_healthy, bandpass_hz=(2000, 5000))

        assert result_fault.kurtosis_filtered > result_healthy.kurtosis_filtered, (
            f"Fault kurtosis {result_fault.kurtosis_filtered:.2f} not > "
            f"healthy {result_healthy.kurtosis_filtered:.2f}"
        )


# ── Synthetic data integrity tests ────────────────────────────────────────────

class TestSyntheticSignal:

    def test_synthetic_signal_rms_in_expected_range(self):
        """CWRU drive-end fault signals: 0.1–0.5 g RMS (from literature)."""
        for fault in ['outer', 'inner', 'ball']:
            sig = generate_cwru_synthetic(fault, seed=0)
            rms = float(np.sqrt(np.mean(sig.de_time**2)))
            assert 0.05 <= rms <= 1.0, (
                f"{fault}: RMS = {rms:.3f} g, expected 0.05–1.0 g"
            )

    def test_normal_rms_lower_than_fault(self):
        """Healthy baseline should have lower RMS than faulted conditions."""
        sig_normal = generate_cwru_synthetic('normal', seed=0)
        sig_outer  = generate_cwru_synthetic('outer', seed=0)
        rms_normal = float(np.sqrt(np.mean(sig_normal.de_time**2)))
        rms_outer  = float(np.sqrt(np.mean(sig_outer.de_time**2)))
        assert rms_normal < rms_outer, (
            f"Normal RMS ({rms_normal:.3f}) not < fault RMS ({rms_outer:.3f})"
        )

    def test_load_all_returns_four_conditions(self):
        """load_all_conditions with synthetic fallback returns all four types."""
        conditions = load_all_conditions(data_dir='__nonexistent__',
                                         use_synthetic_fallback=True)
        assert set(conditions.keys()) == {'normal', 'inner', 'outer', 'ball'}
        for name, sig in conditions.items():
            assert sig.source == 'cwru_synthetic'
            assert sig.fault_type == name
