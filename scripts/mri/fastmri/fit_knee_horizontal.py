"""Fit M4Raw's Horizontal band-energy model to the observed fastMRI prefixes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=2)
def load_solver(path):
    spec = importlib.util.spec_from_file_location("m4raw_band_energy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=24)
def band_profiles(height, width, left, right, counts, beta):
    columns = sorted(range(left, right), key=lambda c: (abs(c - width // 2), c))
    y = np.arange(height) - height // 2
    x = np.asarray(columns) - width // 2
    radius = 1 + np.hypot(y[:, None], x[None, :])
    starts = np.r_[0, counts[:-1]]
    profiles = np.stack([np.add.reduceat((radius**-p).sum(axis=0), starts) / 320**2 for p in beta])
    np.testing.assert_allclose(profiles[0], height * np.diff(np.r_[0, counts]) / 320**2)
    return profiles


def fit_slice(job):
    solver, counts, dimensions, one, two, slots, threshold = job
    module = load_solver(solver)
    profiles = band_profiles(*dimensions, tuple(counts), tuple(module.BETA))
    rates = counts / counts[-1]
    theta = tuple(rates)

    @lru_cache(maxsize=None)
    def fit(v, q):
        return module.fit_fixed(one[:v], two[:v], profiles, v, q, theta=theta)

    forecasts = []
    for r in slots:
        origins, degrees = module.cv_scheme(r + 1, len(counts))
        cv = []
        for q in degrees:
            scores = []
            for v in origins:
                f = fit(v, q)
                j = f["beta_index"]
                a, gamma = f["a"][j], f["gamma"][j]
                errors = []
                for lag in range(1, min(2, r + 1 - v) + 1):
                    b = v + lag - 1
                    value = one[b] if lag == 1 else two[b]
                    forecast = a + np.log(profiles[j, b]) - rates[v - 1]**np.arange(1, q + 1) @ gamma
                    errors.append((np.log(max(float(value), module.EPS)) - forecast)**2)
                scores.append(np.mean(errors))
            cv.append(np.mean(scores) if scores else 0.0)
        q = degrees[module.first_minimum(np.asarray(cv))]
        final = fit(r + 1, q)
        j = final["beta_index"]
        n, _, _ = module.tail_prediction(final["a"][j], j, final["gamma"][j], profiles, r,
                                         threshold=threshold, theta=theta)
        forecasts.append((counts[n], q, final["beta"]))
    return np.asarray(forecasts)


def previous_forecasts(entries, solver_hash, decisions, threshold):
    cached = {}
    for bands, forecasts in entries:
        band_meta = json.loads((bands / "metadata.json").read_text(encoding="utf-8"))
        fit_meta = json.loads((forecasts / "metadata.json").read_text(encoding="utf-8"))
        if fit_meta["threshold_mse"] != threshold or fit_meta["solver_sha256"] != solver_hash:
            raise ValueError(f"Incompatible Horizontal forecast cache: {forecasts}.")
        for role, info in fit_meta["roles"].items():
            if info["trajectory_bank_sha256"] != band_meta["roles"][role]["trajectory_bank_sha256"]:
                raise ValueError(f"Forecasts and observed prefix do not share a source: {forecasts / role}.")
            with np.load(bands / f"{role}.npz", allow_pickle=False) as source, np.load(
                forecasts / f"{role}.npz", allow_pickle=False
            ) as fit:
                counts = fit["decision_counts"]
                if not np.isin(decisions, counts).all():
                    continue
                cols = np.searchsorted(counts, decisions)
                ids = fit["row_ids"]
                np.testing.assert_array_equal(ids, source["row_ids"][:len(ids)])
                pref = np.searchsorted(source["counts"], decisions[-1]) + 1
                one, two = source["one_step"][:, :pref], source["two_step"][:, :pref]
                records = np.stack([fit[k][:, cols] for k in ("forecast_lines", "degree", "beta")], axis=-1)
                for i, key in enumerate(ids):
                    if key in cached:
                        np.testing.assert_array_equal(records[i], cached[key][2])
                    else:
                        cached[key] = (one[i], two[i], records[i])
    return cached


def fit_role(bank, bands, spec, solver, decisions, limit=None, workers=1, cached=None, threshold=.005):
    with np.load(bank, allow_pickle=False) as source:
        arrays = {key: source[key] for key in ("row_ids", "counts", "valid", "mse_model")}
    n = spec["slices"] if limit is None else min(spec["slices"], limit)
    with np.load(bands, allow_pickle=False) as src:
        data = {key: src[key][:n] if key != "counts" else src[key] for key in src.files}
    np.testing.assert_array_equal(data["row_ids"], arrays["row_ids"][:n])
    slots = np.searchsorted(data["counts"], decisions)
    np.testing.assert_array_equal(data["counts"][slots], decisions)
    jobs = []
    indices = []
    fitted = np.empty((n, len(decisions), 3), dtype=float)
    for i in range(n):
        counts = arrays["counts"][i, arrays["valid"][i]]
        np.testing.assert_array_equal(counts[:len(data["counts"])], data["counts"])
        np.testing.assert_equal(counts[-1], data["supports"][i])
        left, right = data["support_bounds"][i]
        dimensions = tuple(map(int, (data["height"][i], data["width"][i], left, right)))
        if cached is not None and data["row_ids"][i] in cached:
            old_one, old_two, fitted[i] = cached[data["row_ids"][i]]
            for old, key in ((old_one, "one_step"), (old_two, "two_step")):
                np.testing.assert_allclose(old, data[key][i, :len(old)], rtol=1e-9, atol=1e-12, equal_nan=True)
            continue
        jobs.append((solver, counts, dimensions, data["one_step"][i], data["two_step"][i], slots, threshold))
        indices.append(i)

    def collect(results):
        for completed, (i, result) in enumerate(zip(indices, results), start=1):
            fitted[i] = result
            if completed % 20 == 0 or completed == len(jobs):
                print(f"{bands.stem}: {completed}/{len(jobs)} new Horizontal fits", flush=True)

    if workers > 1 and jobs:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            collect(executor.map(fit_slice, jobs, chunksize=4))
    else:
        collect(map(fit_slice, jobs))
    print(f"{bands.stem}: {n} complete, {n - len(jobs)} reused", flush=True)
    forecasts, degree, beta = fitted[:, :, 0].astype(np.int32), fitted[:, :, 1].astype(np.int32), fitted[:, :, 2].astype(np.float32)

    hits = arrays["valid"][:n] & (arrays["mse_model"][:n] <= threshold)
    oracle_index = np.where(hits.any(axis=1), hits.argmax(axis=1), -1)
    supported = oracle_index >= 0
    # Unattained slices have no finite oracle error and are still eligible for a forecast.
    native_oracle = arrays["counts"][np.arange(n), np.maximum(oracle_index, 0)]
    report = {}
    for j, c in enumerate(decisions):
        target = np.maximum(native_oracle[supported], c)
        estimate = forecasts[supported, j]
        error = estimate - target
        skill = {
            "median_forecast_lines": float(np.median(forecasts[:, j])), "at_decision": int((forecasts[:, j] == c).sum()),
            "at_full": int((forecasts[:, j] == data["supports"]).sum()),
            "reaches_oracle": int((error >= 0).sum()), "median_error_lines": float(np.median(error)),
            "mean_absolute_error_lines": float(np.abs(error).mean()),
            "decision_only_mean_absolute_error_lines": float((target - c).mean()),
        }
        report[str(c)] = skill
    return dict(row_ids=data["row_ids"], decision_counts=decisions, forecast_lines=forecasts, degree=degree, beta=beta), report, n - len(jobs)


def write_views(source_bank, source_forecasts, views):
    metadata = json.loads((source_forecasts / "metadata.json").read_text(encoding="utf-8"))
    records = {}
    decisions = None
    for role in ("calibration", "test"):
        with np.load(source_forecasts / f"{role}.npz", allow_pickle=False) as data:
            if decisions is None:
                decisions = data["decision_counts"]
            np.testing.assert_array_equal(decisions, data["decision_counts"])
            columns = [data[k] for k in ("forecast_lines", "degree", "beta")]
            for key, *record in zip(data["row_ids"], *columns):
                if key in records:
                    raise ValueError("Duplicate slice ID in the source forecast pool.")
                records[key] = record
    base_hash = sha256(source_bank / "metadata.json")
    for bank, output in views:
        source = json.loads((bank / "metadata.json").read_text(encoding="utf-8"))
        if source.get("source_metadata_sha256") != base_hash:
            raise ValueError(f"Bank is not a subset of the Horizontal source: {bank}.")
        output.mkdir(parents=True, exist_ok=False)
        roles = {}
        for role in ("calibration", "test"):
            path = bank / role / "trajectories.npz"
            with np.load(path, allow_pickle=False) as data:
                ids = data["row_ids"]
            lines, degree, beta = map(np.stack, zip(*(records[i] for i in ids)))
            np.savez_compressed(output / f"{role}.npz", row_ids=ids, decision_counts=decisions,
                                forecast_lines=lines, degree=degree, beta=beta)
            roles[role] = {"slices": len(ids), "trajectory_bank_sha256": sha256(path)}
        summary = {key: metadata[key] for key in ("method", "threshold_mse", "solver_sha256")}
        summary.update(roles=roles, source_forecast_metadata_sha256=sha256(source_forecasts / "metadata.json"))
        (output / "metadata.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("bank", "bands", "output"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    solver = Path(__file__).resolve().parents[3] / "coras/m4raw_horizontal.py"
    parser.add_argument("--solver", type=Path, default=solver)
    parser.add_argument("--decisions", type=int, nargs="+", default=list(range(24, 81, 4)))
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=.0045)
    parser.add_argument("--reuse", type=Path, nargs=2, action="append", default=[], metavar=("BANDS", "FORECASTS"))
    parser.add_argument("--view", type=Path, nargs=2, action="append", default=[], metavar=("SUBSET_BANK", "OUTPUT"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Workers and sample limit must be positive.")
    if not np.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("The threshold must be finite and positive.")
    if args.view and (args.limit is not None or args.calibration_only):
        parser.error("Subset views need both complete source roles.")
    start = time.perf_counter()
    source = json.loads((args.bands / "metadata.json").read_text(encoding="utf-8"))
    bank_meta = json.loads((args.bank / "metadata.json").read_text(encoding="utf-8"))
    if source["checkpoint_sha256"] != bank_meta["checkpoint_sha256"]:
        raise ValueError("Expected the frozen fastMRI checkpoint.")
    args.output.mkdir(parents=True, exist_ok=False)
    roles = ["calibration"] if args.calibration_only else list(source["roles"])
    decisions = np.unique(args.decisions)
    summary = {"method": "observable native complex band residual with M4Raw Horizontal", "threshold_mse": args.threshold,
               "solver_sha256": sha256(args.solver), "roles": {}}
    cached = previous_forecasts(args.reuse, summary["solver_sha256"], decisions, args.threshold)
    for role in roles:
        bank = args.bank / role / "trajectories.npz"
        spec = source["roles"][role]
        if sha256(bank) != spec["trajectory_bank_sha256"]:
            raise ValueError(f"Horizontal observations come from a different {role} bank.")
        records, report, reused = fit_role(bank, args.bands / f"{role}.npz", spec, args.solver, decisions,
                                           args.limit, args.workers, cached, args.threshold)
        np.savez_compressed(args.output / f"{role}.npz", **records)
        summary["roles"][role] = {"slices": len(records["row_ids"]), "reused_slices": reused, "trajectory_bank_sha256": sha256(bank),
                                  "diagnostics_by_decision": report}
    summary["wall_seconds"] = round(time.perf_counter() - start, 3)
    (args.output / "metadata.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.view:
        write_views(args.bank, args.output, args.view)


if __name__ == "__main__":
    main()
