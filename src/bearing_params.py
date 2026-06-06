"""
bearing_params.py — CWRU Bearing Geometry and Fault Frequencies
================================================================
Exact geometry for the two bearings used in the CWRU dataset:
  - Drive End: SKF 6205-2RS  (all fault experiments)
  - Fan End:   SKF 6203-2RS  (secondary bearing)

Bearing fault characteristic frequencies
-----------------------------------------
Given shaft rotation frequency f_r [Hz]:

  BPFO (Ball Pass Frequency Outer race):
    f_bpfo = (Nb/2) * f_r * (1 − (Bd/Pd) * cos(α))

  BPFI (Ball Pass Frequency Inner race):
    f_bpfi = (Nb/2) * f_r * (1 + (Bd/Pd) * cos(α))

  BSF (Ball Spin Frequency):
    f_bsf = (Pd / (2*Bd)) * f_r * (1 − ((Bd/Pd) * cos(α))²)

  FTF (Fundamental Train Frequency / cage):
    f_ftf = (f_r / 2) * (1 − (Bd/Pd) * cos(α))

All fault frequencies are harmonically related to f_r through these
geometric ratios. Sidebands at f_fault ± k*f_r confirm fault activity
vs. structural resonances.

CWRU dataset motor speeds (measured shaft RPM from dataset metadata):
  Load 0 HP → ≈ 1797 RPM (29.95 Hz)
  Load 1 HP → ≈ 1772 RPM (29.53 Hz)
  Load 2 HP → ≈ 1750 RPM (29.17 Hz)
  Load 3 HP → ≈ 1730 RPM (28.83 Hz)

References
----------
Smith, W.A. & Randall, R.B., Rolling element bearing diagnostics using
the Case Western Reserve University data: A benchmark study,
Mech. Syst. Signal Process. 64–65 (2015), 100–131.
DOI: 10.1016/j.ymssp.2015.04.021
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class BearingGeometry:
    """Bearing geometry parameters."""
    name: str
    nb_balls: int          # Number of rolling elements
    bd_mm: float           # Ball diameter [mm]
    pd_mm: float           # Pitch diameter [mm]
    contact_angle_deg: float  # Contact angle [degrees]

    @property
    def ratio(self) -> float:
        """Bd * cos(α) / Pd — geometric ratio used in fault freq formulas."""
        return (self.bd_mm / self.pd_mm) * np.cos(np.radians(self.contact_angle_deg))

    def fault_frequencies(self, rpm: float) -> Dict[str, float]:
        """
        Compute the four bearing fault characteristic frequencies at given RPM.

        Parameters
        ----------
        rpm : float
            Shaft rotation speed [RPM].

        Returns
        -------
        dict with keys: 'bpfo', 'bpfi', 'bsf', 'ftf', 'fr'
            All values in [Hz].
        """
        f_r = rpm / 60.0
        ratio = self.ratio

        bpfo = (self.nb_balls / 2) * f_r * (1 - ratio)
        bpfi = (self.nb_balls / 2) * f_r * (1 + ratio)
        bsf  = (self.pd_mm / (2 * self.bd_mm)) * f_r * (1 - ratio**2)
        ftf  = (f_r / 2) * (1 - ratio)

        return {
            'fr':   round(f_r, 4),
            'bpfo': round(bpfo, 4),
            'bpfi': round(bpfi, 4),
            'bsf':  round(bsf, 4),
            'ftf':  round(ftf, 4),
        }

    def fault_harmonics(self, rpm: float, n_harmonics: int = 3) -> Dict[str, list]:
        """
        Compute n_harmonics of each fault frequency.
        Returns dict {fault_name: [f, 2f, 3f, ...]} in Hz.
        """
        base = self.fault_frequencies(rpm)
        return {
            fault: [round(base[fault] * k, 4) for k in range(1, n_harmonics + 1)]
            for fault in ['bpfo', 'bpfi', 'bsf', 'ftf']
        }


# ── CWRU bearing definitions ──────────────────────────────────────────────────

# Drive end bearing: all CWRU fault experiments use 6205-2RS
# Source: SKF product catalog + CWRU bearing data center documentation
BEARING_DE = BearingGeometry(
    name="SKF 6205-2RS (Drive End)",
    nb_balls=9,
    bd_mm=7.938,    # = 0.3126 inches
    pd_mm=39.040,   # = 1.537 inches
    contact_angle_deg=0.0,
)

# Fan end bearing: 6203-2RS
BEARING_FE = BearingGeometry(
    name="SKF 6203-2RS (Fan End)",
    nb_balls=8,
    bd_mm=6.747,    # = 0.2656 inches
    pd_mm=28.499,   # = 1.122 inches
    contact_angle_deg=0.0,
)

# CWRU shaft speeds by motor load
CWRU_RPM = {
    0: 1797.0,   # No load
    1: 1772.0,   # 1 HP
    2: 1750.0,   # 2 HP
    3: 1730.0,   # 3 HP
}

# CWRU sampling frequencies
FS_12K = 12_000.0   # Standard (most experiments)
FS_48K = 48_000.0   # High-resolution (some experiments)

# Fault diameter labels used in CWRU filename conventions
FAULT_DIAMETERS_IN = [0.007, 0.014, 0.021, 0.028]   # inches

# Expected fault frequency values at 1797 RPM (0 HP load) for reference
_DE_AT_0HP = BEARING_DE.fault_frequencies(CWRU_RPM[0])
# BPFO ≈ 107.36 Hz, BPFI ≈ 162.19 Hz, BSF ≈ 70.57 Hz, FTF ≈ 11.93 Hz


def print_fault_table(bearing: BearingGeometry = BEARING_DE) -> None:
    """Print fault frequency table for all CWRU load conditions."""
    print(f"\n{bearing.name} — Fault Characteristic Frequencies")
    print(f"{'Load':>6} {'RPM':>7} {'f_r [Hz]':>10} {'BPFO':>10} {'BPFI':>10} {'BSF':>10} {'FTF':>10}")
    print("─" * 72)
    for load, rpm in CWRU_RPM.items():
        ff = bearing.fault_frequencies(rpm)
        print(f"{load:>5}HP {rpm:>7.0f} {ff['fr']:>10.2f} {ff['bpfo']:>10.2f} "
              f"{ff['bpfi']:>10.2f} {ff['bsf']:>10.2f} {ff['ftf']:>10.2f}")


if __name__ == "__main__":
    print_fault_table(BEARING_DE)
    print_fault_table(BEARING_FE)
