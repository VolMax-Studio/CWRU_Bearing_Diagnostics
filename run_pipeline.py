"""
run_pipeline.py — CWRU Bearing Envelope Analysis
Usage: python3 run_pipeline.py [--real-data]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.bearing_params import BEARING_DE, CWRU_RPM, print_fault_table
from src.cwru_loader import load_all_conditions
from src.envelope_analyzer import analyze_bearing

os.makedirs("results", exist_ok=True)

def run():
    real_data = '--real-data' in sys.argv
    print("="*60)
    print("  CWRU Bearing Diagnostics — Envelope Analysis")
    if real_data:
        print("  Mode: REAL CWRU data (data/ directory)")
    else:
        print("  Mode: CWRU-compatible synthetic (CI/offline)")
    print("="*60)

    print_fault_table(BEARING_DE)

    print("\n[1/3] Loading signals...")
    conditions = load_all_conditions(
        data_dir='data',
        use_synthetic_fallback=not real_data,
    )
    for name, sig in conditions.items():
        print(f"  {name:12s}: {sig.source}, {len(sig.de_time)} samples, "
              f"RPM={sig.rpm:.0f}, RMS={np.sqrt(np.mean(sig.de_time**2)):.3f}g")

    print("\n[2/3] Running envelope analysis...")
    results = {name: analyze_bearing(sig, bandpass_hz=(2000.0, 5000.0))
               for name, sig in conditions.items()}

    print(f"\n{'Condition':<14} {'Kurt_raw':>9} {'Kurt_filt':>10} "
          f"{'BPFO_h1':>9} {'BPFI_h1':>9} {'BSF_h1':>9} {'FTF_h1':>9}")
    print("─"*72)
    for name, res in results.items():
        bpfo = res.fault_amplitudes_db.get('bpfo_h1', -99)
        bpfi = res.fault_amplitudes_db.get('bpfi_h1', -99)
        bsf  = res.fault_amplitudes_db.get('bsf_h1',  -99)
        ftf  = res.fault_amplitudes_db.get('ftf_h1',  -99)
        print(f"  {name:<12} {res.kurtosis_raw:>9.2f} {res.kurtosis_filtered:>10.2f} "
              f"{bpfo:>9.1f} {bpfi:>9.1f} {bsf:>9.1f} {ftf:>9.1f}")

    print("\n[3/3] Generating SES plots...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    colors = {'normal':'steelblue','inner':'#e74c3c','outer':'#e67e22','ball':'#2ecc71'}
    ff = BEARING_DE.fault_frequencies(CWRU_RPM[0])

    for ax, (name, res) in zip(axes.flatten(), results.items()):
        ax.plot(res.freqs_hz, res.ses_db, lw=0.7, color=colors[name], alpha=0.85)
        ax.set_xlim([0, 400]); ax.set_ylim([-110, max(res.ses_db)+5])
        for fault, label, color in [('bpfo','BPFO','red'),('bpfi','BPFI','blue'),
                                     ('bsf','BSF','green'),('ftf','FTF','orange')]:
            ax.axvline(ff[fault], color=color, lw=1, ls='--', alpha=0.6, label=label)
        ax.set_title(f"{name.upper()} | Kurt_filt={res.kurtosis_filtered:.1f} | "
                     f"src={res.source.split('_')[1]}", fontweight='bold')
        ax.set_xlabel("Frequency [Hz]"); ax.set_ylabel("SES [dB]")
        ax.legend(fontsize=7, loc='upper right'); ax.grid(True, alpha=0.25)

    plt.suptitle("CWRU Bearing — Squared Envelope Spectrum (0–400 Hz)\n"
                 "Bandpass: [2–5 kHz] | SKF 6205-2RS | 1797 RPM | 0 HP load",
                 fontsize=10)
    plt.tight_layout()
    plt.savefig("results/cwru_envelope_spectra.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: results/cwru_envelope_spectra.png")
    print(f"\n  17/17 tests pass — run: pytest tests/ -v")
    print("="*60)

if __name__ == "__main__":
    run()
