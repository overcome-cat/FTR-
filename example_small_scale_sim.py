
"""
example_small_scale_sim.py

Example usage of small_scale_fading.py
Generates sample time series for multiple models, computes PDFs/LCR/AFD,
and saves simple plots and CSVs.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from small_scale_fading import simulate_model, empirical_pdf, empirical_cdf, \
    estimate_K_factor, estimate_m_nakagami, level_crossing_rate, average_fade_duration

# ----------- Config -----------
fs = 2000.0      # Hz
T  = 5.0         # seconds
fD = 100.0       # Hz (max Doppler)
N  = int(T*fs)

# Simulate several models
models = {
    "rayleigh": {"fD": fD, "fs": fs, "T": T, "N_sos": 32},
    "rician":   {"fD": fD, "fs": fs, "T": T, "K_dB": 5.0, "N_sos": 32},
    "nakagami": {"fs": fs, "T": T, "m": 1.5, "omega": 1.0},
    "twdp":     {"fD": fD, "fs": fs, "T": T, "Ktot_dB": 7.0, "Delta": 0.6, "N_sos": 32},
    "ftr":      {"fD": fD, "fs": fs, "T": T, "Ktot_dB": 7.0, "Delta": 0.6, "m_slow": 3.0, "N_sos": 32},
}

signals = {}
for name, p in models.items():
    s = simulate_model(name, p)
    signals[name] = s

# Compute envelopes
env = {name: np.abs(sig) for name, sig in signals.items()}

# Empirical PDFs and CDFs (save plots)
def plot_pdf(x, title, path):
    centers, dens = empirical_pdf(x, bins=200)
    plt.figure(figsize=(7,4.5))
    plt.plot(centers, dens)
    plt.xlabel("Envelope amplitude a")
    plt.ylabel("Probability density")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()

def plot_cdf(x, title, path):
    grids = np.linspace(0, np.quantile(x, 0.999), 300)
    cdf = empirical_cdf(x, grids)
    plt.figure(figsize=(7,4.5))
    plt.plot(grids, cdf)
    plt.xlabel("Envelope amplitude a")
    plt.ylabel("CDF")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()

out_dir = r"E:\python-leaen\communication_test\fading_demo"
import os
os.makedirs(out_dir, exist_ok=True)

summary_rows = []
for name, a in env.items():
    plot_pdf(a, f"Empirical PDF – {name}", f"{out_dir}/pdf_{name}.png")
    plot_cdf(a, f"Empirical CDF – {name}", f"{out_dir}/cdf_{name}.png")
    # Simple estimators
    K_est = estimate_K_factor(a)
    m_est = estimate_m_nakagami(a)
    # LCR/AFD at 0.1 and 0.3 times mean envelope
    for lvl_scale in [0.1, 0.3, 0.707]:
        level = lvl_scale * np.mean(a)
        lcr = level_crossing_rate(a, fs, level)
        afd = average_fade_duration(a, fs, level)
        summary_rows.append({
            "model": name, "level_scale": lvl_scale, "level": level,
            "LCR_Hz": lcr, "AFD_s": afd
        })
    summary_rows.append({"model": name, "level_scale": "—", "level": np.nan,
                         "K_est_linear": K_est, "m_est": m_est})

summary = pd.DataFrame(summary_rows)
summary.to_csv(f"{out_dir}/summary_metrics.csv", index=False)

# Save a short sample CSV of time series
max_save = int(min(N, 20000))
df = pd.DataFrame({f"{k}_I": np.real(v[:max_save]) for k,v in signals.items()})
for k,v in signals.items():
    df[f"{k}_Q"] = np.imag(v[:max_save])
    df[f"{k}_env"] = env[k][:max_save]
df.to_csv(f"{out_dir}/timeseries_samples.csv", index=False)

print("Outputs in:", out_dir)
