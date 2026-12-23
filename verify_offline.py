"""Offline G1 calibration and TCST regression check. No ROS or vehicle I/O."""
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root / "hardware/tools"), str(root / "Underwater-Adaptive-Dynamics/src")]
from finshybrid.predictor import Model
from finshybrid.scales import VS
from tcst_calibrated_bias import BiasCalibration, CalibratedBiasUpdater
from g1_mpc import tcst_mpc_bias, TCST_HORIZON_BETA, TCST_VERTICAL_ALPHA

assets = root / "hardware/assets"
model = Model(assets / "operator.json")
with np.load(assets / "validation.npz", allow_pickle=False) as data:
    pred = model.step(model.lift(np.c_[data["pose"], data["velocity"]]), data["u"])
    innovations = data["next_velocity"] / VS - pred[:, 7:13]
assert innovations.shape == (1690, 6)
sigma = innovations.std(axis=0, ddof=1)
np.testing.assert_allclose(sigma, [.02056314533,.03598811608,.03624878737,.24873341336,.06667072295,.09421698730], atol=1e-8)
assert TCST_VERTICAL_ALPHA == 3.75 and tuple(TCST_HORIZON_BETA) == (.85,1.,.4,.7,.7,.7)
observer = CalibratedBiasUpdater(BiasCalibration(tuple(sigma)))
prev = np.zeros(6)
for y in innovations:
    update = observer.update(y)
    raw = update["b"].copy()
    applied, _, _ = tcst_mpc_bias(update, prev)
    np.testing.assert_array_equal(update["b"], raw)
    assert np.linalg.norm(applied) <= .25 + 1e-12
    assert np.linalg.norm(applied - prev) <= .01 + 1e-12
    prev = applied
print("PASS: G1 calibration and TCST output limits on 1690 validation transitions")
