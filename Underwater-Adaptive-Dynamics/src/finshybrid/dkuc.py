"""DKUC: DE101 Kx full learned velocity and pose-increment Koopman model.

Shares the historical encoder and optimizer with G1, but never evaluates Fossen.
The model grid is 100 ms. A pose increment is a world translation plus a body
SO(3) rotation vector, as in reproduction/de101/historical/comparison/models.py.
"""
from pathlib import Path
import json

import numpy as np

from .encoder import init_encoder, encode
from .geometry import rotation, euler, exp_so3
from .predictor import Model
from .scales import PC, PS, VS, DT


def rotation_log(matrices):
    """Principal SO(3) logarithm; NumPy equivalent of historical as_rotvec()."""
    r = np.asarray(matrices, dtype=float)
    skew = np.stack((r[:, 2, 1]-r[:, 1, 2], r[:, 0, 2]-r[:, 2, 0],
                     r[:, 1, 0]-r[:, 0, 1]), axis=-1) / 2
    sine = np.linalg.norm(skew, axis=1)
    cosine = np.clip((np.trace(r, axis1=1, axis2=2)-1)/2, -1, 1)
    theta = np.arctan2(sine, cosine)
    out = skew * (theta / np.maximum(sine, 1e-15))[:, None]
    small = theta < 1e-7
    out[small] = skew[small] * (1+theta[small, None]**2/6)
    for i in np.flatnonzero((np.pi-theta) < 1e-6):
        _, axes = np.linalg.eigh((r[i]+r[i].T)/2)
        axis = axes[:, -1]
        if axis @ skew[i] < 0:
            axis = -axis
        out[i] = theta[i]*axis
    return out


def initialize(data, seed):
    meta, weights = init_encoder(data, seed, 'G1')
    latent = encode(data['x'], meta, weights, 'G1')
    target = np.c_[data['y'][:, 7:13], encode(data['y'], meta, weights, 'G1')]
    p0, p1 = data['x'][:, 1:7]*PS+PC, data['y'][:, 1:7]*PS+PC
    dr = rotation_log(rotation(p0).transpose(0, 2, 1) @ rotation(p1))
    delta = np.c_[p1[:, :3]-p0[:, :3], dr]
    delta_scale = np.maximum(delta.std(0), 1e-4)
    design = np.c_[latent, data['u']]
    gram = design.T @ design / len(design) + .003*np.eye(16)
    k = np.zeros((22, 16))
    k[:16] = np.linalg.solve(gram, design.T @ target / len(design)).T
    k[16:] = np.linalg.solve(gram, design.T @ (delta/delta_scale) / len(design)).T
    return meta, weights, k, np.maximum(latent.std(0), .2), delta_scale


class DKUCModel(Model):
    """Portable NumPy predictor; inherited API only shares state/encoder layout."""
    def __init__(self, path):
        self.raw = json.loads(Path(path).read_text())
        if self.raw.get('family') != 'DKUC' or self.raw.get('dt_seconds') != DT:
            raise ValueError('Expected DKUC model with dt=0.1 s')
        if self.raw.get('historical_arm') != 'Kx':
            raise ValueError('DKUC must learn full velocity and full pose increment')
        self.meta = {k: np.array(v) for k, v in self.raw['meta'].items()}
        arrays = [np.array(v) for v in self.raw['arrays']]
        self.k, self.weights = arrays[0], arrays[1:]
        self.delta_scale = np.array(self.raw['delta_scale'])
        if self.k.shape != (22, 16) or self.delta_scale.shape != (6,):
            raise ValueError('Invalid DKUC readout dimensions')
        if not all(np.isfinite(v).all() for v in [*arrays, self.delta_scale, *self.meta.values()]):
            raise ValueError('Nonfinite DKUC parameters')

    def step(self, z, normalized_wrench, bias=None):
        z, u = np.atleast_2d(z), np.atleast_2d(normalized_wrench)
        if z.shape[1] != 46 or u.shape != (len(z), 6):
            raise ValueError('Expected z=(batch,46), u=(batch,6)')
        if bias is not None and np.any(bias):
            raise ValueError('DKUC experiment has no online correction')
        if not np.isfinite(z).all() or not np.isfinite(u).all():
            raise ValueError('Nonfinite DKUC input')
        raw = np.c_[z[:, 36:], u] @ self.k.T
        p = z[:, 1:7]*PS+PC
        delta = raw[:, 16:]*self.delta_scale
        pose = np.c_[p[:, :3]+delta[:, :3],
                     euler(rotation(p) @ exp_so3(delta[:, 3:]))]
        out = np.c_[z[:, :1], (pose-PC)/PS, raw[:, :6],
                    np.zeros((len(z), 23)), raw[:, 6:16]]
        if not np.isfinite(out).all():
            raise FloatingPointError('Nonfinite DKUC prediction')
        return out


def export(path, predictor, meta, delta_scale):
    raw = dict(family='DKUC', historical_arm='Kx', dt_seconds=DT,
               latent_dimension=10, nominal_physics=False,
               pose_increment='world_translation_and_body_SO3_rotvec',
               meta={k: v.tolist() for k, v in meta.items()},
               arrays=[v.tolist() for v in predictor.arrays()],
               delta_scale=delta_scale.tolist())
    Path(path).write_text(json.dumps(raw, indent=2, allow_nan=False)+'\n')


def torch_predictor(meta, weights, k, delta_scale, device='cpu'):
    # Lazy import keeps portable inference independent of PyTorch.
    import torch
    from .torch_model import Predictor

    class DKUCPredictor(Predictor):
        def __init__(self):
            super().__init__(meta, weights, k, 'A', device)
            self.mask[:] = 1
            self.delta_scale = self.t(delta_scale)

        def fossen(self, *args):
            raise AssertionError('DKUC must never call Fossen')

        def step(self, z, u):
            raw = torch.cat((z[:, 36:], u), -1) @ self.k.T
            p = z[:, 1:7]*self.ps+self.pc
            delta = raw[:, 16:]*self.delta_scale
            rr = self.rotation(p) @ self.exp(delta[:, 3:])
            angles = torch.stack((
                torch.asin(torch.clamp(-rr[:, 1, 2], -1+1e-12, 1-1e-12)),
                torch.atan2(rr[:, 0, 2], rr[:, 2, 2]),
                torch.atan2(rr[:, 1, 0], rr[:, 1, 1])), -1)
            pose = (torch.cat((p[:, :3]+delta[:, :3], angles), -1)-self.pc)/self.ps
            return torch.cat((z[:, :1], pose, raw[:, :6],
                              torch.zeros_like(z[:, 13:36]), raw[:, 6:16]), -1)

        def objective(self, x, us, ys, latent_scale, anchor):
            return (super().objective(x, us, ys, latent_scale, anchor)
                    + 1e-4*((self.k[16:]-anchor[0][16:])**2).mean())

    return DKUCPredictor()


def main():
    import argparse
    import hashlib
    import time
    import torch
    from .train import load, windows, EagerTrainer
    from .torch_model import GraphTrainer, score, fixture

    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('train', 'validation', 'output'):
        ap.add_argument('--'+name, type=Path, required=True)
    ap.add_argument('--seed', type=int, default=281)
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    ap.add_argument('--cuda-graph', action='store_true')
    args = ap.parse_args()
    if args.output.exists() or args.steps < 1 or (args.cuda_graph and args.device != 'cuda'):
        ap.error('Need new output, positive steps and CUDA for graph capture')
    if args.train.resolve() == args.validation.resolve():
        ap.error('Train and validation must be separate')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    data, valid = load(args.train), load(args.validation)
    ids, vi = windows(data), windows(valid)[::8]
    if len(ids) < 128 or not len(vi):
        ap.error('Need 128 continuous train windows and validation windows')
    meta, weights, k, scale, ds = initialize(data, args.seed)
    p = torch_predictor(meta, weights, k, ds, args.device)
    initial_score = score(p, valid, vi)
    contraction = 1.
    if not np.isfinite(initial_score):
        anchor = np.zeros_like(k); anchor[6:16, :10] = np.eye(10)
        for contraction in (.5, .25, .125, .0625, 0.):
            with torch.no_grad():
                p.k.copy_(p.t(anchor+contraction*(k-anchor)))
            initial_score = score(p, valid, vi)
            if np.isfinite(initial_score):
                break
        else:
            raise RuntimeError('No feasible initialization')
    args.output.mkdir(parents=True)
    rng = np.random.default_rng(args.seed+510)
    driver = (GraphTrainer if args.cuda_graph else EagerTrainer)(
        p, fixture(data, rng.choice(ids, 128, False)), scale)
    best = (initial_score, p.arrays(), 0)
    trace, accepted, start = [], 0, time.monotonic()
    for tick in range(1, args.steps+1):
        loss, ok = driver.update(fixture(data, rng.choice(ids, 128, False)), tick)
        accepted += int(ok)
        if tick % 100 == 0:
            value = score(p, valid, vi)
            trace.append(dict(step=tick, validation8=value if np.isfinite(value) else None,
                              loss=loss if np.isfinite(loss) else None, accepted=accepted))
            print(json.dumps(trace[-1]), flush=True)
            if value < best[0]:
                best = (value, p.arrays(), tick)
    with torch.no_grad():
        for dest, array in zip([p.k, *p.w], best[1]):
            dest.copy_(p.t(array))
    export(args.output/'operator.json', p, meta, ds)
    # A 15-step validation rollout checks exported inference, never selects on test.
    portable = DKUCModel(args.output/'operator.json')
    ii = windows(valid, 15)[:4]
    batch = fixture(valid, ii, 15)
    with torch.no_grad():
        expected = p.rollout(p.t(batch[0]), p.t(batch[1])).cpu().numpy()
    z = portable.lift(np.c_[valid['pose'][ii], valid['velocity'][ii]])
    max_error = 0.
    for j in range(15):
        z = portable.step(z, batch[1][j])
        max_error = max(max_error, float(np.max(np.abs(z-expected[j]))))
    if max_error > 1e-9:
        raise RuntimeError(f'Torch/NumPy prediction mismatch: {max_error}')
    record = dict(family='DKUC', historical_arm='Kx', seed=args.seed, steps=args.steps,
                  accepted=accepted, best_step=best[2], validation8=best[0],
                  initial_validation8=initial_score, contraction=contraction,
                  trace=trace, elapsed_s=time.monotonic()-start, device=args.device,
                  cuda_graph=args.cuda_graph, torch_numpy_15step_max_abs=max_error,
                  data_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest()
                               for name, path in [('train', args.train), ('validation', args.validation)]})
    (args.output/'training.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: v for k, v in record.items() if k != 'trace'}), flush=True)


if __name__ == '__main__':
    main()
