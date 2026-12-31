# Where the result files come from

The analysis JSONs are written by the scripts in `scripts/analysis/`, listed in
`scripts/analysis/README.md`. The two `.jsonl` files hold the evaluation and the benchmark:

| File | Written by | Rows |
|---|---|---|
| `ledger.jsonl` | `scripts/tools/eval_runs.py`: a full validation sweep of each run's final checkpoint (`val_nll_full_sweep`) and of its saved checkpoints (`curve`) | 29, one per run |
| `wallclock.jsonl` | `scripts/bench_wallclock.py`, tag `final_mb12` | 32 |

The decode timings in `wallclock.jsonl` were measured by an earlier version of the code: the
benchmark here measures training and prefill only.

## Checkpoints

The analysis JSONs were measured on the checkpoints in two public Hugging Face repos. No login
is needed; files land in `<MSPS_OUT_ROOT>/out/<run>/`, where the scripts look for them.

- [`ryankim17920/mechanistic-sps`](https://huggingface.co/ryankim17920/mechanistic-sps): the
  20B final of every paper run, weights only. Every analysis that reads a final:
  `python scripts/tools/hf_export.py download <run>`.
- [`ryankim17920/mechanistic-sps-extra`](https://huggingface.co/ryankim17920/mechanistic-sps-extra):
  what two analyses read beyond the finals.
  - `a17/a17_trajectory_partB_{tiedattn,afsps}_<B>B.json`: the weights-only checkpoints at 1, 2,
    3, 4, 6, 8, 12 and 16B tokens (`<run>/ladder/`) and the final of `s_two_tower_afsps_20b`,
    which the main repo does not hold. The 20B point of `tiedattn` is its final in the main repo.

    ```
    python scripts/tools/hf_export.py download --extra s_two_tower_w0_equal_tiedattn_20b s_two_tower_afsps_20b
    python scripts/tools/hf_export.py download s_two_tower_w0_equal_tiedattn_20b
    scripts/run/eval_shim.sh scripts/analysis/a17_trajectory.py partB --arm tiedattn
    scripts/run/eval_shim.sh scripts/analysis/a17_trajectory.py partB --arm afsps
    ```
  - `a21_emb_divergence_s_two_tower_seq6_20b{,_seed2}.json`: `emb_ladder.pt`, the state table,
    prediction table and LM head of each of the run's 21 checkpoints (every 1B tokens, the 18B
    pre-decay branch point and the final), extracted bit for bit. With only the final (or
    nothing) in the run directory, `a21_emb_divergence.py` reads the tables from it and gives
    the same result as the full checkpoints. `--functional` also needs the final.

    ```
    python scripts/tools/hf_export.py download --extra s_two_tower_seq6_20b s_two_tower_seq6_20b_seed2
    python scripts/tools/hf_export.py download s_two_tower_seq6_20b s_two_tower_seq6_20b_seed2
    scripts/run/eval_shim.sh scripts/analysis/a21_emb_divergence.py --run s_two_tower_seq6_20b --functional
    scripts/run/eval_shim.sh scripts/analysis/a21_emb_divergence.py --run s_two_tower_seq6_20b_seed2 --functional
    ```

The other intermediate checkpoints were not kept. The loss-vs-compute curves are read from
`ledger.jsonl`, and the a17 part A results (full ladders of `untied`, `seq6`, `single`) stand as
committed.
