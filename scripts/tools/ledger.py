"""Append-only ledger of evaluation results (one JSON object per line).

eval_runs.py appends one record per evaluated run to the live ledger,
<MSPS_OUT_ROOT>/results/ledger.jsonl (repo_paths.live_ledger()); a re-evaluation appends
a new record and readers take the newest record per run (latest_per_run). The rows
of the paper's runs are committed in repo_paths.LEDGER.

    python scripts/tools/ledger.py --list [--run X]   # one line per record
    python scripts/tools/ledger.py --show N           # record N (0-based), pretty-printed
Add --ledger PATH to read another ledger (e.g. --ledger scripts/analysis/results/ledger.jsonl).
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import repo_paths  # noqa: E402

# Bump when the record shape changes incompatibly.
SCHEMA = 1


def env_provenance():
    """Whether the Triton cache is node-local. One shared on a network filesystem can return
    wrong kernels silently, so `triton_cache_node_local` marks a trustworthy number."""
    tcd = os.environ.get("TRITON_CACHE_DIR")
    return {"triton_cache_node_local": bool(tcd) and os.path.abspath(tcd).startswith("/tmp/")}


def append(record, path=None):
    """Append one record as a single JSON line. Never rewrites existing lines."""
    path = path or repo_paths.live_ledger()
    line = json.dumps(record, default=str)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
    return record


def load(path=None):
    """All records, oldest first."""
    path = path or repo_paths.live_ledger()
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


def latest_per_run(records=None, path=None):
    """Newest record per run, in first-seen order."""
    out = {}
    for r in load(path) if records is None else records:
        if r.get("run") is not None:
            out[r["run"]] = r
    return out


def cmd_list(path, run=None):
    records = [r for r in load(path) if run is None or r.get("run") == run]
    print(f"{path}  ({len(records)} records)")
    print(f"{'#':>3s} {'run':40s} {'val NLL':>9s} {'tri':>3s}")
    for i, r in enumerate(records):
        tri = {True: "ok", False: "BAD"}.get(r.get("triton_cache_node_local"), "?")
        nll = r.get("val_nll_full_sweep")
        print(f"{i:>3d} {str(r.get('run'))[:40]:40s} "
              f"{'-' if nll is None else f'{nll:.4f}':>9s} {tri:>3s}")
    print("tri = Triton cache node-local (BAD: possibly wrong kernels)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="one line per record (the default)")
    g.add_argument("--show", type=int, metavar="N", help="record N (0-based), pretty-printed")
    ap.add_argument("--run", help="--list: only this run")
    ap.add_argument("--ledger", help="ledger file to read (default: repo_paths.live_ledger())")
    a = ap.parse_args(argv)
    path = Path(a.ledger) if a.ledger else repo_paths.live_ledger()
    if a.show is not None:
        print(json.dumps(load(path)[a.show], indent=2, default=str))
    else:
        cmd_list(path, a.run)


if __name__ == "__main__":
    main()
