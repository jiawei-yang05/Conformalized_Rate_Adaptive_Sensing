"""Section 4.1 timing and exact candidate-specific q90 calibration.

No evaluation labels or experiment paths enter this numerical module.
"""
from __future__ import annotations

import hashlib
import numpy as np

from .hv_quantile import weighted_quantile_rows
from .numerics import _stable_logistic

SUPPORT = np.arange(5, 32, dtype=np.int32)
DECISIONS = np.arange(5, 10, dtype=np.int32)


def fingerprint(*arrays):
    h = hashlib.sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        h.update(str((a.dtype.str, a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def timing(omega, labels):
    """All augmented points, including the candidate query, use the same rule."""
    omega = np.asarray(omega, dtype=np.float64)
    labels = np.asarray(labels)
    assert omega.ndim == labels.ndim == 1 and omega.shape == labels.shape
    assert np.isfinite(omega).all() and ((omega >= 0) & (omega <= 1)).all()
    cuts = np.quantile(omega, np.arange(1, 10)/10, method='linear')
    groups = np.searchsorted(cuts, omega, side='right')
    sizes = np.bincount(groups, minlength=10)
    counts = np.array([np.bincount(groups, weights=labels <= r, minlength=10)
                       for r in DECISIONS], dtype=np.int32).T
    other = counts[groups] - (labels[:, None] <= DECISIONS)
    R = np.max(np.where(5*other <= sizes[groups, None], DECISIONS, 5), axis=1)
    return R.astype(np.int32), cuts, groups, sizes


def timing_reference(omega, labels):
    omega = np.asarray(omega, dtype=np.float64)
    cuts = np.quantile(omega, np.arange(1, 10)/10, method='linear')
    groups = np.searchsorted(cuts, omega, side='right')
    result = []
    for j in range(len(labels)):
        members = np.flatnonzero(groups == groups[j])
        feasible = [5]
        for r in range(5, 10):
            count = sum(int(labels[k] <= r) for k in members if k != j)
            if 5*count <= len(members): feasible.append(r)
        result.append(max(feasible))
    return np.asarray(result, np.int32)


def squared(a, b):
    return np.maximum(np.sum(a*a, axis=1)[:, None] + np.sum(b*b, axis=1)[None, :] - 2*a@b.T, 0)


def geometry(a, b, with_poly):
    if with_poly:
        return np.stack([(a[:, None, 0]-b[None, :, 0])**2, squared(a[:, 1:], b[:, 1:])])
    return squared(a, b)[None, :, :]


def calibration_terms(log, residual):
    log = log.copy(); np.fill_diagonal(log, -np.inf)
    maximum = log.max(1)
    weights = np.exp(log-maximum[:, None]); total = weights.sum(1)
    weights /= total[:, None]
    order = np.argsort(residual, kind='mergesort')
    cumulative = np.cumsum(weights[:, order], axis=1)
    return residual[order], cumulative, np.argmax(cumulative >= .9, axis=1).astype(np.int32), maximum+np.log(total)


def evaluate(terms, residual_cal, query_log, query_residual):
    """Exact sharing within ONE fixed calibration configuration only.

    query_residual has shape (queries, compatible labels), already floored at R.
    Query atoms enter every calibration row's LOO correction.
    """
    values, cumulative, base, den = terms
    weights = np.exp(query_log-query_log.max(0)[None, :]); weights /= weights.sum(0)[None, :]
    order = np.argsort(residual_cal, kind='mergesort')
    query_quantile = weighted_quantile_rows(values, weights.T[:, order], .9)
    masses = _stable_logistic(query_log-den[:, None]).T
    nq, nc = masses.shape
    rows = np.broadcast_to(np.arange(nc, dtype=np.int32), (nq, nc))
    def lower_bound(target, upper):
        lower = np.zeros((nq, nc), np.int32); upper = np.broadcast_to(upper, (nq, nc)).copy()
        while np.any(lower < upper):
            mid = (lower+upper)//2; left = cumulative[rows, mid] >= target
            upper = np.where(left, mid, upper); lower = np.where(left, lower, mid+1)
        return np.minimum(lower, len(values)-1)
    safe = np.minimum(masses, np.nextafter(1., 0.))
    before = values[lower_bound((.9-safe)/(1-safe), base)]
    after_target = .9/(1-safe)
    after = values[lower_bound(np.minimum(after_target, 1.), np.full(nc, len(values)-1, np.int32))]
    insertion = np.searchsorted(values, query_residual, side='right')
    cdf_before = np.where((insertion > 0)[:, :, None],
        cumulative[np.arange(nc)[None, None, :], np.maximum(insertion-1, 0)[:, :, None]], 0.)
    e = query_residual[:, :, None]; mass = masses[:, None, :]
    result = np.broadcast_to(before[:, None, :], (nq, query_residual.shape[1], nc)).copy()
    below = e < before[:, None, :]
    reaches = below & ((1-mass)*cdf_before+mass >= .9)
    result[reaches] = np.broadcast_to(e, result.shape)[reaches]
    use_after = ~below & (after_target <= 1)[:, None, :] & (after[:, None, :] <= e)
    result[use_after] = np.broadcast_to(after[:, None, :], result.shape)[use_after]
    use_query = (~below & ~use_after) | np.broadcast_to((masses == 1)[:, None, :], result.shape)
    result[use_query] = np.broadcast_to(e, result.shape)[use_query]
    score = residual_cal[None, None, :]-result
    qs = query_residual-query_quantile[:, None]
    objective = (np.sum(score*(.9-(score < 0)), axis=2)+qs*(.9-(qs < 0)))/(nc+1)
    counts = np.sum(score >= qs[:, :, None], axis=2).astype(np.int32)
    ties = np.sum(score == qs[:, :, None], axis=2).astype(np.int32)
    return objective, counts, ties, np.broadcast_to(query_quantile[:, None], query_residual.shape)


def direct(state, residual, tau):
    """Independent row-wise augmented weighted quantiles; bounded memory."""
    residual = np.asarray(residual, dtype=float)
    scores = np.empty(len(residual)); quantiles = np.empty(len(residual))
    for j in range(len(residual)):
        log = -np.sum((state-state[j])**2/tau, axis=1); log[j] = -np.inf
        weights = np.exp(log-log.max()); weights /= weights.sum()
        order = np.argsort(residual, kind='mergesort')
        cumulative = np.cumsum(weights[order])
        pos = min(int(np.searchsorted(cumulative, .9, side='left')), len(residual)-1)
        quantiles[j] = residual[order[pos]]; scores[j] = residual[j]-quantiles[j]
    objective = np.mean(scores*(.9-(scores < 0)))
    return objective, int(np.sum(scores[:-1] >= scores[-1])), int(np.sum(scores[:-1] == scores[-1])), quantiles[-1], scores


def prediction(counts, ncal, R):
    accepted = counts/ncal > .1
    raw = np.max(np.where(accepted, SUPPORT, -1), axis=1)
    return np.maximum(np.where(raw < 0, 31, raw), R).astype(np.int32)
