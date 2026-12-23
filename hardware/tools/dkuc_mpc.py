"""Full learned DKUC dynamics for the same bounded, latent-recursive MPC."""
from pathlib import Path

import numpy as np

from finshybrid.dkuc import DKUCModel
from finshybrid.scales import US
from fossen_mpc import H, wrapped


class DKUCPlant:
    """Use the frozen full-velocity AND pose heads; no nominal physics call."""
    def __init__(self, model_path, nominal, matrix):
        self.model_path = Path(model_path).resolve()
        self.model = DKUCModel(self.model_path)
        if self.model.raw.get('nominal_physics') is not False:
            raise ValueError('DKUC must use full learned dynamics without Fossen')
        self.matrix = np.asarray(matrix, dtype=float)
        if self.matrix.shape != (6,8) or not np.isfinite(self.matrix).all():
            raise ValueError('Expected finite six-axis, eight-channel force map')

    def rollout_batch(self, state, forces):
        forces = np.asarray(forces, dtype=float)
        if (forces.ndim != 3 or forces.shape[2] != 8 or min(forces.shape[:2]) == 0
                or not np.isfinite(forces).all()):
            raise ValueError('Expected finite (batch,horizon,8) channel forces')
        state = self.model._state(state)
        if state.shape != (1,12):
            raise ValueError('Expected one initial state')
        if np.max(np.abs(state[:,[3,5]])) >= 1.:
            raise ValueError('DKUC prediction outside feasible attitude domain')
        # Encode once from the observation. Every finite-difference probe uses
        # identical initial latent state, then retains its own recursive memory.
        z = np.repeat(self.model.lift(state), len(forces), axis=0)
        inputs = (forces @ self.matrix.T)/US
        result = []
        for j in range(forces.shape[1]):
            z = self.model.step(z, inputs[:,j])
            physical = self.model.physical(z)
            if not np.isfinite(physical).all() or np.max(np.abs(physical[:,[3,5]])) >= 1.:
                raise ValueError('DKUC prediction outside feasible attitude domain')
            result.append(physical)
        return np.stack(result, axis=1)

    def rollout(self, state, forces):
        return self.rollout_batch(state, np.asarray(forces)[None])[0]

    def trajectory_sensitivity(self, state, forces, move):
        eps = 1e-4
        delta = np.asarray(move).T.reshape(-1,H,8)*eps
        values = self.rollout_batch(state, np.concatenate([forces[None]+delta, forces[None]-delta]))
        n = len(delta)
        diff = values[:n]-values[n:]
        diff[:,:,3:6] = wrapped(diff[:,:,3:6])
        return (diff/(2*eps)).transpose(1,2,0).reshape(H*12,n)
