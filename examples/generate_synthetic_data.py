"""Regenerate demonstration inputs; all values are SYNTHETIC, seed=20261207."""

from pathlib import Path

import numpy as np
import pandas as pd

from pharma_optimizer.doe import box_behnken
from pharma_optimizer.rheology import herschel_bulkley

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261207)
    generic_rng = np.random.default_rng(20261208)
    reference = np.linspace(0, 10, 24)
    pd.DataFrame(
        {
            "sample_id": [f"S{i + 1:03d}" for i in range(24)],
            "reference": reference,
            "signal": 2 + 3 * reference + generic_rng.normal(0, 0.3, 24),
            "measurement": generic_rng.normal(50, 5, 24),
            "batch": ["A"] * 12 + ["B"] * 12,
        }
    ).to_csv(out / "synthetic_research.csv", index=False)
    design = box_behnken(3, centers=5)
    a, b, c = [design[col].to_numpy() for col in design]
    design["size_nm"] = (
        160
        + 22 * a
        - 15 * b
        + 10 * c
        + 14 * a * a
        + 8 * b * b
        + 6 * c * c
        + 4 * a * b
        + rng.normal(0, 2, len(a))
    )
    design["efficiency_pct"] = (
        80 + 5 * a + 4 * b - 2 * c - 4 * a * a - 3 * b * b - 2 * c * c + rng.normal(0, 0.6, len(a))
    )
    design.to_csv(out / "synthetic_formulation.csv", index=False)
    t = np.array([0, 0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24])
    y = 0.14 * np.sqrt(t)
    y[1:] += rng.normal(0, 0.004, len(t) - 1)
    pd.DataFrame({"time": t, "fraction": y}).to_csv(out / "synthetic_release.csv", index=False)
    rate = np.geomspace(0.1, 100, 30)
    stress = herschel_bulkley(rate, 2, 3, 0.65) * np.exp(rng.normal(0, 0.015, len(rate)))
    pd.DataFrame({"rate_s": rate, "stress_pa": stress, "viscosity_pa_s": stress / rate}).to_csv(
        out / "synthetic_flow.csv", index=False
    )
    omega = np.geomspace(0.1, 100, 20)
    pd.DataFrame(
        {"omega_rad_s": omega, "storage_pa": 100 * omega**0.15, "loss_pa": 30 * omega**0.3}
    ).to_csv(out / "synthetic_oscillatory.csv", index=False)
    pd.DataFrame(
        {
            "strain_pct": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10],
            "storage_pa": [100, 101, 99, 100, 98, 97, 92, 75, 40, 20],
        }
    ).to_csv(out / "synthetic_amplitude.csv", index=False)
    temp = np.linspace(20, 45, 11)
    pd.DataFrame(
        {
            "temperature_c": temp,
            "storage_pa": 5 * np.exp((temp - 20) / 7),
            "loss_pa": 30 + temp - 20,
        }
    ).to_csv(out / "synthetic_temperature.csv", index=False)
    pd.DataFrame({"a": rng.normal(50, 5, 12), "b": rng.normal(56, 6, 12)}).to_csv(
        out / "synthetic_groups.csv", index=False
    )
    pd.DataFrame(
        {
            "failure_mode": ["Aggregation", "Low loading", "Viscosity drift"],
            "severity": [8, 7, 6],
            "occurrence": [4, 3, 5],
            "detection": [3, 4, 3],
            "rationale": ["Synthetic scoring example"] * 3,
        }
    ).to_csv(out / "synthetic_fmea.csv", index=False)


if __name__ == "__main__":
    main()
