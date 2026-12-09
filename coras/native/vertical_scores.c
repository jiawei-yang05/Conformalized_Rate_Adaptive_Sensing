/* Candidate-specific augmented q90 scores. Input arrays are row-major. */
#include <stdint.h>
#include <stdlib.h>

static int lower_bound(const double *cdf, double target, int hi, int last) {
    int lo = 0;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (cdf[mid] >= target) hi = mid;
        else lo = mid + 1;
    }
    return lo < last ? lo : last;
}

/* Match NumPy's contiguous float64 add.reduce summation order. */
static double pairwise_sum(const double *a, int n) {
    if (n < 8) {
        double value = -0.0;
        for (int i = 0; i < n; ++i) value += a[i];
        return value;
    }
    if (n <= 128) {
        double r[8] = {a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]};
        int i = 8;
        for (; i <= n - 8; i += 8) {
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        }
        double value = ((r[0]+r[1])+(r[2]+r[3])) + ((r[4]+r[5])+(r[6]+r[7]));
        for (; i < n; ++i) value += a[i];
        return value;
    }
    int left = (n / 2) & ~7;
    return pairwise_sum(a, left) + pairwise_sum(a + left, n - left);
}

#ifdef _WIN32
__declspec(dllexport)
#endif
int score_queries(int nc, int nq, int nl, int nv, const double *cdf,
                  const int32_t *values, const int32_t *base,
                  const int32_t *cal_residual, const double *masses,
                  const int32_t *quantile, const int32_t *query_residual,
                  const int32_t *insertion, const uint8_t *compatible,
                  double *objective, int32_t *counts) {
    int32_t *before = malloc((size_t)nc * sizeof(*before));
    int32_t *after = malloc((size_t)nc * sizeof(*after));
    double *loss = malloc((size_t)nc * sizeof(*loss));
    if (!before || !after || !loss) {
        free(before); free(after); free(loss);
        return -1;
    }
    for (int q = 0; q < nq; ++q) {
        const double *mass = masses + (size_t)q * nc;
        int offset = q * nl;
        for (int i = 0; i < nc; ++i) {
            const double *row = cdf + (size_t)i * nv;
            double p = mass[i] < 1.0 ? mass[i] : 0x1.fffffffffffffp-1;
            double rest = 1.0 - p;
            double high = 0.9 / rest;
            before[i] = values[lower_bound(row, (0.9-p)/rest, base[i], nv-1)];
            after[i] = high <= 1.0 ? values[lower_bound(row, high, nv-1, nv-1)] : INT32_MAX;
        }
        int previous = INT32_MIN;
        double previous_objective = 0.0;
        int previous_count = 0;
        for (int l = 0; l < nl; ++l) {
            int at = offset + l;
            if (!compatible[at]) continue;
            int e = query_residual[at];
            if (e != previous) {
                int qscore = e - quantile[q];
                int below = insertion[at];
                int count = 0;
                for (int i = 0; i < nc; ++i) {
                    int correction = e;
                    if (mass[i] != 1.0) {
                        if (e < before[i]) {
                            double probability = below ? cdf[(size_t)i*nv + below-1] : 0.0;
                            if ((1.0-mass[i])*probability+mass[i] < 0.9) correction = before[i];
                        } else if (after[i] <= e) {
                            correction = after[i];
                        }
                    }
                    int score = cal_residual[i] - correction;
                    count += score >= qscore;
                    loss[i] = score * (0.9 - (score < 0));
                }
                previous = e;
                previous_count = count;
                previous_objective =
                    (pairwise_sum(loss, nc) + qscore*(0.9-(qscore < 0))) / (nc+1);
            }
            counts[at] = previous_count;
            objective[at] = previous_objective;
        }
    }
    free(before); free(after); free(loss);
    return 0;
}
