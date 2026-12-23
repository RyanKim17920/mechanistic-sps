"""`eval_runs.arch_of` reads the raw Hydra config, not `model.config`.

It has to resolve the `read_map` input alias the way `TwoTowerConfig` does: a config that
says `read_map: sequential` trains, so it must also be classified and FLOP-counted, and its
ledger row must carry the canonical value.
"""
import pathlib
import sys

import pytest
from omegaconf import OmegaConf

_TOOLS = pathlib.Path(__file__).resolve().parents[4] / "scripts" / "tools"
sys.path.insert(0, str(_TOOLS))

E = pytest.importorskip("eval_runs")

from modeling.models.two_tower.core import TwoTowerConfig  # noqa: E402
from plotting.flops import forward_flops_per_token  # noqa: E402


def two_tower_cfg(read_map, **over):
    config = dict(hidden_size=768, n_head=12, intermediate_size=2304, block_size=1024,
                  state_n_layer=6, pred_n_layer=6, read_source="state_kv", read_map=read_map)
    config.update(over)
    return OmegaConf.create({"model": {
        "_target_": "modeling.models.two_tower.core.TwoTowerModel", "config": config}})


def flops_of(cfg):
    fam, depth, extra = E.arch_of(cfg)
    return forward_flops_per_token(fam, depth, int(cfg.model.config.hidden_size),
                                   intermediate_size=cfg.model.config.intermediate_size,
                                   two_tower=extra["two_tower"])


@pytest.mark.parametrize("depths", [dict(), dict(state_n_layer=9, pred_n_layer=3)])
def test_sequential_alias_is_classified_and_counted_as_final(depths):
    alias, final = two_tower_cfg("sequential", **depths), two_tower_cfg("final", **depths)
    assert E.arch_of(alias) == E.arch_of(final)
    fam, _, extra = E.arch_of(alias)
    assert fam == "two_tower"
    assert extra["read_map"] == extra["two_tower"]["read_map"] == "final"
    assert flops_of(alias) == flops_of(final)


def test_arch_of_records_what_the_model_config_stores():
    for read_map in ("sequential", "final", "post", "pre"):
        stored = TwoTowerConfig(block_size=1024, read_map=read_map).read_map
        assert E.arch_of(two_tower_cfg(read_map))[2]["read_map"] == stored


def test_canonical_read_maps_are_not_rewritten():
    assert E.arch_of(two_tower_cfg("post"))[2]["read_map"] == "post"
    assert flops_of(two_tower_cfg("post")) == flops_of(two_tower_cfg("final"))   # same read head
    assert flops_of(two_tower_cfg("pre")) < flops_of(two_tower_cfg("post"))


def test_unknown_read_map_is_still_rejected():
    for unknown in ("Sequential", "seq", "sideways"):
        cfg = two_tower_cfg(unknown)
        assert E.arch_of(cfg)[2]["read_map"] == unknown       # passed through, not guessed
        with pytest.raises(ValueError, match="unknown read_map"):
            flops_of(cfg)
