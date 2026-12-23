"""Hardware KRBF interface using the verified handoff algorithm unchanged."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HANDOFF = Path(__file__).resolve().parents[2]/'hardware-smc-krbf-handoff'
ALGORITHM = HANDOFF/'algorithms.py'
manifest = json.loads((HANDOFF/'MANIFEST.json').read_text())

# The delivery is a provenance baseline, not an editable runtime copy.
def _expected_hash():
    # MANIFEST uses a file list; keep a strict check against its recorded hash.
    files = manifest.get('files', manifest)
    if isinstance(files, dict):
        value = files['algorithms.py']
        return value['sha256'] if isinstance(value, dict) else value
    return next(row['sha256'] for row in files if row['path']=='algorithms.py')

if hashlib.sha256(ALGORITHM.read_bytes()).hexdigest()!=_expected_hash():
    raise ValueError('KRBF handoff algorithm hash mismatch')
spec = importlib.util.spec_from_file_location('hardware_krbf_algorithm', ALGORITHM)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
KRBFModel = core.KRBFModel
KRBFPlant = core.KRBFPlant
fit_fixed_dictionary = core.fit_fixed_dictionary


def model_digest(folder):
    """Hash both the weights and their physical units/state contract."""
    folder=Path(folder)
    return hashlib.sha256(b''.join(name.encode()+b'\0'+(folder/name).read_bytes()
                         for name in ('contract.json','model.npz'))).hexdigest()


def attitude_input_response(plant, state, horizon=8):
    """Offline level-attitude input check in the common Unity convention.

    Probe a constant pure body moment, with all other wrench components zero.
    Positive torque about body X/Z should initially increase the corresponding
    angle and angular velocity at level attitude with positive inertia. This
    checks learned input gains, separately from a controller's feedback gains.
    A pass is a necessary deployment diagnostic, not a stability certificate.
    """
    state=np.asarray(state,float)
    if state.shape!=(12,) or np.max(abs(state[[3,5]]))>1e-10 or np.max(abs(state[6:]))>1e-10:
        raise ValueError('Input response probe requires level attitude and zero velocity')
    eps=1e-4; inverse=np.linalg.pinv(plant.matrix)
    angles=[]; rates=[]
    for axis in range(3):
        probe=np.tile(inverse[:,axis+3]*eps,(horizon,1))
        gain=(plant.rollout(state,probe)-plant.rollout(state,-probe))/(2*eps)
        angles.append(gain[:,axis+3].tolist())
        rates.append(gain[:,axis+9].tolist())
    angle=np.asarray(angles);rate=np.asarray(rates)
    failed=[axis for axis in (0,2) if not (np.all(angle[axis]>0) and rate[axis,0]>0)]
    return dict(axes=['roll_x','yaw_y','pitch_z'],sample_dt_sec=plant.model.dt,
        probe='constant pure body moment; fixed initial lift; zero other wrench components',
        angle_gain_rad_per_nm=angles,angular_velocity_gain_rps_per_nm=rates,
        failed_roll_pitch_axes=[['roll_x','yaw_y','pitch_z'][axis] for axis in failed],
        passed=not failed,hardware_dispatch=False)
