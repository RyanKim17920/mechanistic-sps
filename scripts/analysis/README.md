# Analyses

| File | Role |
|---|---|
| `runs.yaml`, `registry.py` | The trained runs: label, seeds and role of each model, and the run lists of the scripts below. No analysis script types a run name in code. |
| `common.py` | What the GPU analyses share: checkpoint loading, the attention views of each family, sampling constants and the noise floor recorded with every result. |
| `results/` | `ledger.jsonl`, `wallclock.jsonl` and the analysis JSONs; `results/SOURCES.md` says what they were measured on. |

A mean over seeds uses the first two runs of a model, in the order `runs.yaml` gives. The GPU
analyses need `MSPS_DATA_ROOT` (and `MSPS_OUT_ROOT` when the checkpoints are elsewhere); see
"Setup" in `docs/REPRODUCIBILITY.md`.

## The analyses behind the result JSONs

Each GPU analysis loads trained checkpoints (`common.load`, i.e. `scripts/tools/eval_runs.py`)
and writes `results/<analysis>_<run>[_<variant>].json`. Run them on a GPU node with a
node-local Triton cache, which `scripts/run/eval_shim.sh` creates (they assert its marker), e.g.
`scripts/run/eval_shim.sh scripts/analysis/a5_induction.py --run <run>`.

| Script | Writes | Used for |
|---|---|---|
| `a2_knockout.py` | `a2_knockout_*`, `a2_ctx_knockout_*` (`--standard-ctx`) | read reach: Fig. state-access (a), Tab. readdepth_full |
| `a3_distance_nll.py` | `a3_distance_nll_*` | loss by repeat distance (input of g3) |
| `a5_induction.py` | `a5_induction_*` | previous-token mass, induction lift: Tab. circuit(-full) |
| `a8_headpatch.py` | `a8_headpatch_*` | head selection reused by a9 |
| `a9_patching.py` | `a9_patching_*` (`--ctrl-mode`, `--n-ctrl-draws 100`: the controls) | head ablation, controls, patching, the induction sweep: Tabs. circuit, control-counts, patching, token-gain; Fig. app-ctrl-dist |
| `a10_pathtrace.py` | `a10_pathtrace_*` | path tracing (App. patching) |
| `a12_depth_lesion.py` | `a12_depth_lesion_*` (`--ablation mean`: `_mean`) | whole-layer lesions: Figs. read-depth (b, c), gain-diag (b) |
| `a13_read_depth_cap.py` | `a13_read_depth_cap_*` (`--impose-map post`: `_impose_post`) | read-depth caps and floors: Fig. read-depth (a), Tab. readdepth_full |
| `a16_grad_orthogonality.py` | `a16_grad_orthogonality_*` (`--untrained`: `_init`) | gradient cosines: Fig. app-gradcos |
| `a17_trajectory.py` | `a17/a17_trajectory_part{A,B}_*` | gradient cosines along the checkpoint ladder (part B: App. grad) |
| `a18_read_edge_grad.py` | `a18_read_edge_grad_*` | read-edge gradients (App. grad) |
| `a20_role_probe.py` | `a20_role_probe_*` (`--untrained`: `_init`) | role probes: Figs. state-access (b), gain-diag (a), Tab. probe_floors |
| `a21_emb_divergence.py` | `a21_emb_divergence_*` | prediction-table replacement (App. archabl) |

Most analyses read only the final checkpoints (`hf_export.py download <run>`, from
[`ryankim17920/mechanistic-sps`](https://huggingface.co/ryankim17920/mechanistic-sps)). Two also
read earlier checkpoints, which are in
[`ryankim17920/mechanistic-sps-extra`](https://huggingface.co/ryankim17920/mechanistic-sps-extra)
(`hf_export.py download --extra <run>`; the exact commands are in `results/SOURCES.md`):
`a17_trajectory.py partB` reads the weights-only ladder at 1, 2, 3, 4, 6, 8, 12 and 16B tokens of
its two arms, and `a21_emb_divergence.py` reads the three embedding tables of every checkpoint of
Sequential 6+6 (seeds 1, 2), extracted into one `emb_ladder.pt` per run. a17 part A (arms
`untied`, `seq6`, `single`) needs full ladders that were not kept; its committed results are
the record.

Three CPU scripts re-aggregate committed JSONs and reproduce their outputs byte for byte:
`g3_final_read_mechanism.py` (repeat-distance gain shares and probe gaps: Tabs. finalread,
token-gain), `a12_compare_ablation.py` (`a12_depth_lesion_zero_vs_mean.json`: Tab.
lesion_mean) and `g4_standard_compare.py` (Transformer comparisons, App. readreach).
