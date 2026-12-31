# Which State Should Prediction Read?

Code, configs and results for *Which State Should Prediction Read? A Mechanistic Analysis of
State–Prediction Separation* (Ryan Kim, 2026).

**Paper:** [arXiv:2611.36917](https://arxiv.org/abs/2611.36917) ([PDF](paper/paper.pdf)) | **Checkpoints:** [`ryankim17920/mechanistic-sps`](https://huggingface.co/ryankim17920/mechanistic-sps)

<p align="center">
  <img src="assets/fig_frontier.png" alt="Validation loss versus training compute, and final loss relative to the Transformer across model sizes" width="900">
</p>

Validation loss against training compute (a–d), and final loss minus the Transformer's at
four sizes from 11.5M to 327M non-embedding parameters (e). Sequential (green) beats the
Transformer and Two-tower at every budget and every size.

State–Prediction Separation (SPS) gives persistent state and next-token prediction separate
token slots but shares all their weights. We give the two streams separate weights and trace
how information is written and read: state heads record each token's predecessor, and
prediction heads match against that record. Prediction relies most on the latest state, yet
SPS never reads its top state layer. This motivates **Sequential**, where every prediction
layer reads the final state, compared with **Two-tower**, where each prediction layer reads
the same-depth state.

<p align="center">
  <img src="assets/fig1_architecture.png" alt="Transformer, SPS, Two-tower and Sequential architectures" width="900">
</p>

## Key results

Validation loss (nats/token, FineWeb-Edu, 20B tokens, two-seed means):

| Model | Two-tower | Sequential | Non-emb. params | GFLOPs/token |
|---|---|---|---|---|
| 12+12 | 2.733 | **2.702** | 184.1M | 0.751 |
| 6+6 | 2.838 | **2.801** | 92.0M | 0.414 |
| Transformer (12L) | 2.865 | | 92.0M | 0.414 |
| SPS | 2.797 | | 92.0M | 0.756 |

- At equal non-embedding parameters and FLOPs, Sequential beats the Transformer at every size
  from 11.5M to 327M, by 0.042–0.079 nats/token, and has higher zero-shot accuracy on eight tasks.
- Sequential 12+12 beats a 24-layer Transformer (2.756), and Sequential 6+6 matches SPS
  within 0.005 at 55% of its FLOPs.

## Quick start

```bash
uv sync                  # Python 3.10, PyTorch 2.9
make smoke               # a few training steps of every model family (CPU, about a minute)
make check               # golden gates: configs, initial weights, training steps, data order, tests (CPU)
python scripts/tools/hf_export.py download s_two_tower_seq6_20b   # a trained checkpoint
```

Training (one 8×H100 node per run), evaluation, and the corpus and data order are in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). The mechanistic analyses, and the paper
figures and tables each one feeds, are in
[`scripts/analysis/README.md`](scripts/analysis/README.md); their results are committed in
`scripts/analysis/results/`.
Tests: `uv run python -m pytest`.

## Paper names and code names

| Paper | Class | Set by | Run names |
|---|---|---|---|
| Transformer | `full_attention_model.Model` | `model: standard` | `s_full_attention_*` |
| SPS | `sps.SPSModel` | `model: sps` | `s_sps_w64_*` |
| Two-tower | `two_tower.core.TwoTowerModel` | `read_map: post` | `s_two_tower_w0_equal*` |
| Sequential | `two_tower.core.TwoTowerModel` | `read_map: final` | `s_two_tower_seq*` |

Sequential is the two-tower model with every prediction layer reading the final state
layer. Both arms share one forward pass, which runs the state tower and then the prediction
tower with no recurrence. `read_map: sequential` is accepted as an alias of `final` and is
stored as `final`. The `w0` in run names is historical. The full table is in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md#paper-names-and-code-names).

## License

MIT. The model code started from the SPS reference implementation
([lil-lab/sps](https://github.com/lil-lab/sps), see `UPSTREAM.md`).

## Citation

```bibtex
@misc{kim2026whichstate,
  title  = {Which State Should Prediction Read? A Mechanistic Analysis of State--Prediction Separation},
  author = {Ryan Kim},
  year   = {2026},
  eprint = {2611.36917},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url    = {https://arxiv.org/abs/2611.36917}
}
```

This work builds on SPS (Monea et al., 2026, [arXiv:2607.01218](https://arxiv.org/abs/2607.01218)).
