"""6R UFCA with per-model limits and independent FK verification. Poses are base_T_TCP."""

import numpy as np


def rigid(T):
    T = np.array(T, dtype=float, copy=True)
    if (
        T.shape[-2:] != (4, 4)
        or not np.isfinite(T).all()
        or not np.allclose(T[..., 3, :], [0, 0, 0, 1], atol=1e-8)
    ):
        raise ValueError("invalid transform")
    U, s, V = np.linalg.svd(T[..., :3, :3])
    if np.any(abs(s - 1) > 1e-4) or np.any(np.linalg.det(U @ V) < 0):
        raise ValueError("invalid rotation")
    T[..., :3, :3] = U @ V
    return np.ascontiguousarray(T)


def limits(model):
    if hasattr(model, "pre"):
        return model.q_lo, model.q_hi
    return model.LOWER, model.UPPER


def make(model):
    from ufca_ik.ufca_ik_c import UfcaIKC

    if hasattr(model, "pre"):  # repository RobotModel, base frame is identity
        pre, post, tool = model.pre, model.post, model.T_tool
        base = np.eye(4)
    else:  # Isaac ArmKin
        pre, post, axes = zip(*model.joints)
        if set(axes) != {"Z"}:
            raise ValueError("expected revolute Z axes")
        base, tool = model.base, model.tcp
    lo, hi = limits(model)
    if (
        len(pre) != 6
        or len(post) != 6
        or np.shape(lo) != (6,)
        or np.shape(hi) != (6,)
        or not np.all(np.isfinite([lo, hi]))
        or not np.all(lo < hi)
    ):
        raise ValueError("expected six joint limits")
    after = [rigid(B @ A) for B, A in zip(post, [*pre[1:], tool])]
    return UfcaIKC(rigid(base @ pre[0]), after, limits=list(zip(lo, hi)))


def verified_batch(solver, model, targets, seed):
    """One candidate or None per independent target, all relative to the same seed."""
    q = np.asarray(seed, float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("bad seed")
    T = rigid(targets)
    if T.ndim != 3 or not len(T):
        raise ValueError("expected N x 4 x 4 poses, N > 0")
    lo, hi = limits(model)
    branches, _ = solver.ik_batch(T, nthreads=2)
    if len(branches) != len(T):
        raise ValueError("incomplete IK batch")
    result = []
    for goal, S in zip(T, branches):
        S = S[((S >= lo) & (S <= hi)).all(axis=1)]
        ordered = S[np.argsort(np.linalg.norm(S - q, axis=1))]
        result.append(next((x.copy() for x in ordered if np.max(abs(model.fk(x) - goal)) <= 1e-5), None))
    return result


def algebraic(solver, model, T, q):
    return verified_batch(solver, model, [T], q)[0]
