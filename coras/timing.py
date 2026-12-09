import numpy as np


def pattern(groups_cal, group_query, targets, decisions, groups):
    present = groups_cal == group_query
    sizes = np.bincount(groups_cal, minlength=groups)
    sizes[group_query] += 1
    hits = targets[:, None] <= decisions
    counts = np.zeros((groups, len(decisions)), dtype=np.int32)
    np.add.at(counts, groups_cal, hits)
    query_R = np.max(np.where(5 * counts[group_query] <= sizes[group_query],
                             decisions, decisions[0]))
    other = counts[groups_cal] - hits
    hypothetical = np.r_[decisions, decisions[-1] + 1]
    other = other[None, :, :] + (present[None, :, None] &
                                (hypothetical[:, None, None] <= decisions))
    cal_R = np.max(np.where(5 * other <= sizes[groups_cal, None], decisions,
                            decisions[0]), axis=2).astype(np.int32)
    return query_R, cal_R


def configurations(cal_entropy, test_entropy, targets, decisions, support, groups,
                   *, exact_order_statistics=False):
    partitions, vectors = {}, {}
    query_times, mapping, query_groups = [], [], []
    quantiles = np.arange(1, groups) / groups
    for value in test_entropy:
        augmented = np.r_[cal_entropy, value]
        if exact_order_statistics and len(cal_entropy) % groups == 0:
            cuts = np.sort(augmented)[np.arange(1, groups) * (len(cal_entropy) // groups)]
        else:
            cuts = np.quantile(augmented, quantiles, method="linear")
        membership = np.searchsorted(cuts, augmented, side="right")
        key = membership.tobytes()
        if key not in partitions:
            rq, rows = pattern(membership[:-1], membership[-1], targets, decisions, groups)
            ids = [vectors.setdefault(row.tobytes(), len(vectors)) for row in rows]
            partitions[key] = rq, np.asarray(ids)[np.searchsorted(decisions, support)]
        rq, ids = partitions[key]
        query_times.append(rq)
        mapping.append(ids)
        query_groups.append(membership[-1])
    return (np.array([np.frombuffer(key, dtype=np.int32) for key in vectors]),
            np.asarray(query_times, np.int32), np.asarray(mapping, np.int32),
            np.asarray(query_groups, np.int32))
