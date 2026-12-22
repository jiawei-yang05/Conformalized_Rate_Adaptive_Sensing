import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coras import fashion
from coras.native_scores import NativeScores
from coras.paper import configuration, finish, fingerprint, limit_queries, summarize
from coras.storage import code_hashes, environment, load_cache, oracle, run_directory, save, write_json


def main():
    parser = argparse.ArgumentParser(description="Reproduce a Fashion-MNIST paper split.")
    for name in ("cache", "bank", "residuals", "native", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--config", choices=("fashion_main", "fashion_cal1000", "fashion_c002"),
                        default="fashion_main")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--shards", action="append", default=[], type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = configuration(args.config)
    pair = next((pair for pair in config["runs"] if pair["seed"] == args.seed), None)
    if pair is None:
        parser.error("Seed is outside the paper manifest")
    if args.workers < 1:
        parser.error("Choose at least one worker")
    cal, test, reference = fashion.split(args.seed, pair["test_seed"], config["calibration"], config["test"])
    test = limit_queries(test, args.query_limit)
    cache = load_cache(args.cache)
    expected = [("train", i) for i in range(50000, 52000)] + [("test", i) for i in range(10000)]
    identities = [(r["source_split"], int(r["source_index"])) for r in cache["rows"]]
    if identities != expected:
        raise ValueError("Cache rows must follow the source order in the Fashion-MNIST paper protocol")
    shards = [path for folder in args.shards for path in sorted(folder.glob("*.npz"))]
    target_path = args.cache / "target_features.npy"
    entropy = np.load(target_path, allow_pickle=False)[:, 12].astype(float)
    if len(entropy) != len(identities):
        raise ValueError("Reference entropy does not match cache")
    threshold = config["threshold"]
    reference_target = oracle(cache["loss"][test], threshold)[0]
    reference_rate = (np.maximum(reference_target, 3) + 1) / 32
    native = NativeScores(args.native)
    protocol = dict(config=args.config, settings={k: v for k, v in config.items() if k != "runs"},
                    **pair, query_limit=args.query_limit, cache=cache["hashes"],
                    inputs=fingerprint({**{k: getattr(args, k) for k in ("bank", "residuals", "native")},
                                        "entropy": target_path, "runner": Path(__file__),
                                        **{f"shard_{i}": p for i, p in enumerate(shards)}}),
                    code=code_hashes(), environment=environment())
    with run_directory(args.output, protocol, args.resume) as out:
        write_json(out / "split.json", dict(calibration=[identities[i] for i in cal],
                   test=[identities[i] for i in test], entropy_reference=[identities[i] for i in reference]))
        cuts = np.quantile(entropy[reference], np.arange(1, 10) / 10)
        summary = {}
        for method, kind, outcome in fashion.predict(cache, config, cal, test, native,
                (args.bank, args.residuals, shards), out, args.workers):
            stop = outcome["stop"]
            loss = cache[kind][test]
            target, hit = oracle(loss, threshold)
            sampling = (stop + 1) / 32
            data = dict(**outcome, row_ids=test, source_split=np.asarray(identities)[test, 0],
                        source_index=np.asarray([i for _, i in identities])[test],
                        target=target, has_hit=hit, covered=stop >= target,
                        success=loss[np.arange(len(stop)), stop] <= threshold, sampling=sampling,
                        excess=sampling - reference_rate, true_entropy=entropy[test],
                        entropy_group=np.searchsorted(config["plot_edges"], entropy[test], side="right"),
                        entropy_decile=np.searchsorted(cuts, entropy[test], side="right"))
            save(out / f"{method}.npz", **data)
            summary[method] = summarize(data)
        finish(out, summary)


if __name__ == "__main__":
    main()
