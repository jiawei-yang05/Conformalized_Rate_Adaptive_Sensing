import ctypes

import numpy as np
from numpy.ctypeslib import ndpointer

from .hv_quantile import weighted_quantile_rows
from .numerics import _stable_logistic


class NativeScores:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(path.resolve()))
        self.score = self.library.score_queries
        double, integer, mask = (
            ndpointer(dtype=dtype, flags="C_CONTIGUOUS") for dtype in (np.float64, np.int32, np.uint8)
        )
        self.score.argtypes = [ctypes.c_int] * 4 + [
            double, integer, integer, integer, double, integer,
            integer, integer, mask, double, integer,
        ]
        self.score.restype = ctypes.c_int

    def evaluate(self, terms, grouped, residual, query_log, query_residual, insertion, compatible):
        order, values, _ = grouped
        cdf, den = terms
        weights = np.exp(query_log - query_log.max(axis=0))
        weights /= weights.sum(axis=0)
        quantile = weighted_quantile_rows(residual[order], weights.T[:, order], .9).astype(np.int32)
        masses = np.ascontiguousarray(_stable_logistic(query_log - den[:, None]).T)
        base = np.argmax(cdf >= .9, axis=1).astype(np.int32)
        nquery, nlabel = query_residual.shape
        ncal, nvalue = cdf.shape
        objective = np.full((nquery, nlabel), np.inf)
        counts = np.zeros((nquery, nlabel), np.int32)
        status = self.score(ncal, nquery, nlabel, nvalue, cdf, values, base, residual, masses,
                            quantile, query_residual, insertion, compatible, objective, counts)
        if status:
            raise MemoryError("Native Vertical score workspace allocation failed")
        return objective, counts


def residual_groups(residual):
    order = np.argsort(residual, kind="mergesort")
    values, first = np.unique(residual[order], return_index=True)
    return order, values, np.r_[first[1:] - 1, len(order) - 1]


def compact_terms(cc, inverse, order, ends):
    n = len(order)
    cdf = np.empty((n, len(ends)))
    den = np.empty(n)
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        row = np.arange(stop - start)
        weights = -np.einsum("kij,k->ij", cc[:, start:stop], inverse)
        weights[row, start + row] = -np.inf
        peak = weights.max(axis=1)
        weights -= peak[:, None]
        np.exp(weights, out=weights)
        total = weights.sum(axis=1)
        weights /= total[:, None]
        ordered = np.take(weights, order, axis=1)
        np.cumsum(ordered, axis=1, out=ordered)
        cdf[start:stop] = ordered[:, ends]
        den[start:stop] = peak + np.log(total)
    return cdf, den
