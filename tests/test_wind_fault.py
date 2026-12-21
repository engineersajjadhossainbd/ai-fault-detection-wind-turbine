import numpy as np
from wind_fault.simulator import simulate_scada, power_curve, RATED_KW
from wind_fault.models import train_evaluate

def test_power_curve_shape():
    p = power_curve(np.array([0, 3, 8, 12, 20, 26], dtype=float))
    assert p[0] == 0 and p[3] == RATED_KW and p[4] == RATED_KW and p[5] == 0
    assert 0 < p[2] < RATED_KW

def test_simulator_labels_and_columns():
    df = simulate_scada(n=3000, seed=1)
    assert len(df) == 3000
    assert 0.03 < df.fault.mean() < 0.35
    assert set(df.fault_type.unique()) <= {"none","gearbox_overheat","blade_imbalance","pitch_fault","sensor_drift"}
    assert df.loc[df.fault==1, "power_deviation_index"].mean() > df.loc[df.fault==0, "power_deviation_index"].mean()

def test_models_beat_chance():
    df = simulate_scada(n=8000, seed=2)
    res = train_evaluate(df, seed=2)
    for name in ("pdi_rule", "isolation_forest", "mlp_classifier"):
        assert res[name]["roc_auc"] > 0.70, (name, res[name])
