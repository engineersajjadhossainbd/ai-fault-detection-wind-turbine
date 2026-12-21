"""Synthetic wind-turbine SCADA simulator.

Generates 10-minute SCADA-like records from a physics-based power curve with
injected, labelled fault episodes. All data are SIMULATED for method
development and teaching; they are not measurements from a real turbine.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

RATED_KW = 1500.0
CUT_IN, RATED_WS, CUT_OUT = 3.0, 12.0, 25.0
FAULT_TYPES = ("gearbox_overheat", "blade_imbalance", "pitch_fault", "sensor_drift")

def power_curve(wind_speed: np.ndarray) -> np.ndarray:
    """Idealised turbine power curve (kW): cubic rise, rated plateau, cut-out."""
    ws = np.asarray(wind_speed, dtype=float)
    p = np.zeros_like(ws)
    rise = (ws >= CUT_IN) & (ws < RATED_WS)
    p[rise] = RATED_KW * (ws[rise] ** 3 - CUT_IN ** 3) / (RATED_WS ** 3 - CUT_IN ** 3)
    p[(ws >= RATED_WS) & (ws < CUT_OUT)] = RATED_KW
    return p

def simulate_scada(n: int = 20000, fault_fraction: float = 0.12,
                   seed: int = 42) -> pd.DataFrame:
    """Simulate `n` 10-minute SCADA records with injected fault episodes."""
    rng = np.random.default_rng(seed)
    # Autocorrelated wind speed (AR(1) around a Weibull-like mean)
    noise = rng.normal(0, 1.6, n)
    ws = np.empty(n); ws[0] = 8.0
    for i in range(1, n):
        ws[i] = 0.92 * ws[i-1] + 0.08 * 8.5 + noise[i] * 0.45
    ws = np.clip(ws, 0.5, 28.0)
    expected = power_curve(ws)
    power = expected * rng.normal(1.0, 0.03, n)
    rotor = np.clip(5 + ws * 1.15, 5, 19) * rng.normal(1, 0.02, n)
    gearbox_temp = 42 + power / RATED_KW * 28 + rng.normal(0, 1.5, n)
    vibration = 0.25 + power / RATED_KW * 0.35 + rng.normal(0, 0.05, n)
    pitch = np.where(ws > RATED_WS, (ws - RATED_WS) * 2.2, 0.0) + rng.normal(0, 0.4, n)
    fault = np.zeros(n, dtype=int)
    fault_type = np.array(["none"] * n, dtype=object)
    # Inject fault episodes until roughly fault_fraction of records are faulty
    target = int(n * fault_fraction)
    while fault.sum() < target:
        start = int(rng.integers(0, n - 200)); length = int(rng.integers(30, 180))
        seg = slice(start, start + length)
        kind = str(rng.choice(FAULT_TYPES))
        fault[seg] = 1; fault_type[seg] = kind
        if kind == "gearbox_overheat":
            gearbox_temp[seg] += rng.uniform(14, 24); power[seg] *= rng.uniform(0.82, 0.92)
        elif kind == "blade_imbalance":
            vibration[seg] += rng.uniform(0.7, 1.3); power[seg] *= rng.uniform(0.88, 0.96)
        elif kind == "pitch_fault":
            pitch[seg] += rng.uniform(6, 12); power[seg] *= rng.uniform(0.62, 0.8)
        else:  # sensor_drift: reported wind speed drifts, power looks anomalous
            ws[seg] *= rng.uniform(1.18, 1.35)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="10min"),
        "wind_speed_ms": ws, "power_kw": np.clip(power, 0, RATED_KW * 1.05),
        "expected_power_kw": expected, "rotor_rpm": rotor,
        "gearbox_temp_c": gearbox_temp, "vibration_mm_s": np.clip(vibration, 0, None),
        "pitch_deg": pitch, "fault": fault, "fault_type": fault_type,
    })
    df["power_deviation_index"] = power_deviation_index(df)
    return df

def power_deviation_index(df: pd.DataFrame) -> pd.Series:
    """PDI = (expected - actual) / rated power. Large positive => under-producing."""
    return (df["expected_power_kw"] - df["power_kw"]) / RATED_KW

FEATURES = ["wind_speed_ms", "power_kw", "rotor_rpm", "gearbox_temp_c",
            "vibration_mm_s", "pitch_deg", "power_deviation_index"]
