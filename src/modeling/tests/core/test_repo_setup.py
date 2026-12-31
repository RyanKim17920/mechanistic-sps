"""Repository plumbing: executable shims, src/repo_paths.py, the sampler's start offset."""
import importlib
import random
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]


@pytest.mark.skipif(shutil.which("git") is None or not (REPO / ".git").exists(),
                    reason="needs a git checkout")
def test_run_shell_scripts_are_executable_in_git():
    """torchrun --no-python execs rank_shim.sh directly (mode 100755 in git)."""
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-s", "scripts/run/*_shim.sh"],
                         capture_output=True, text=True, check=True).stdout
    modes = {line.split("\t")[1]: line.split()[0] for line in out.splitlines()}
    assert {"scripts/run/eval_shim.sh", "scripts/run/rank_shim.sh"} <= set(modes)
    assert all(m == "100755" for m in modes.values()), modes


ENV_NAMES = ("DATA_ROOT", "OUT_ROOT", "LOG_DIR", "HF_REPO", "RESULTS", "NODE_LOCAL_CACHE")


def _clear_env(monkeypatch, names=ENV_NAMES):
    for name in names:
        monkeypatch.delenv("MSPS_" + name, raising=False)


def _reload_repo_paths(monkeypatch, tmp_path, env, dotenv=None):
    import repo_paths
    _clear_env(monkeypatch)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    if dotenv is not None:
        (tmp_path / ".env").write_text(dotenv)
        repo_paths._load_dotenv(tmp_path / ".env")
    return importlib.reload(repo_paths) if dotenv is None else repo_paths


def test_repo_paths_require_env_with_clear_message(monkeypatch, tmp_path):
    rp = _reload_repo_paths(monkeypatch, tmp_path, {})
    _clear_env(monkeypatch)   # in case <repo>/.env sets them
    with pytest.raises(RuntimeError, match="MSPS_DATA_ROOT is not set"):
        rp.data_root()
    assert rp.hf_repo() == "ryankim17920/mechanistic-sps"   # public default, overridable
    monkeypatch.setenv("MSPS_HF_REPO", "someone/else")
    assert rp.hf_repo() == "someone/else"
    assert rp.RESULTS == REPO / "scripts" / "analysis" / "results"   # repo-relative default


def test_repo_paths_defaults_follow_data_root(monkeypatch, tmp_path):
    rp = _reload_repo_paths(monkeypatch, tmp_path, {"MSPS_DATA_ROOT": str(tmp_path)})
    assert rp.out_root() == tmp_path
    assert rp.run_dir("r") == tmp_path / "out" / "r"
    assert rp.log_dir() == tmp_path / "logs"
    assert rp.live_ledger() == tmp_path / "results" / "ledger.jsonl"
    assert rp.live_ledger() != rp.LEDGER   # evaluation never appends to the committed file


def test_dotenv_fills_unset_variables_only(monkeypatch, tmp_path):
    rp = _reload_repo_paths(monkeypatch, tmp_path, {"MSPS_OUT_ROOT": "/from/env"},
                            dotenv="# comment\nMSPS_DATA_ROOT=/from/dotenv\n"
                                   "MSPS_OUT_ROOT=/from/dotenv/out\nnot a line\n")
    assert rp.data_root() == Path("/from/dotenv")
    assert rp.out_root() == Path("/from/env")


def test_results_dir_override(monkeypatch, tmp_path):
    """RESULTS is fixed at import, so reload again afterwards: later tests read the default."""
    try:
        rp = _reload_repo_paths(monkeypatch, tmp_path, {"MSPS_RESULTS": "/elsewhere"})
        assert rp.RESULTS == Path("/elsewhere")
        assert rp.LEDGER == Path("/elsewhere/ledger.jsonl")
    finally:
        monkeypatch.undo()
        _clear_env(monkeypatch, names=("RESULTS",))
        import repo_paths
        assert importlib.reload(repo_paths).RESULTS == REPO / "scripts" / "analysis" / "results"


def test_empty_variable_counts_as_unset(monkeypatch, tmp_path):
    rp = _reload_repo_paths(monkeypatch, tmp_path, {"MSPS_DATA_ROOT": "/data", "MSPS_OUT_ROOT": ""})
    assert rp.out_root() == Path("/data")
    monkeypatch.setenv("MSPS_OUT_ROOT", "/out")
    assert rp.out_root() == Path("/out")


def _source_env_sh(tmp_path, env):
    """Source scripts/run/env.sh in a clean bash from a stand-in repo root without a .env
    file; return the MSPS_* variables it exports."""
    (tmp_path / "scripts" / "run").mkdir(parents=True)
    (tmp_path / "scripts" / "train.py").touch()
    shutil.copy(REPO / "scripts" / "run" / "env.sh", tmp_path / "scripts" / "run" / "env.sh")
    p = subprocess.run(["bash", "-c", "source scripts/run/env.sh && env"], cwd=tmp_path,
                       env={"PATH": "/usr/bin:/bin", **env}, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return dict(line.split("=", 1) for line in p.stdout.splitlines()
                if line.startswith("MSPS_"))


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_env_sh_defaults_follow_data_root(tmp_path):
    default = _source_env_sh(tmp_path / "default", {"MSPS_DATA_ROOT": "/data"})
    assert default == {"MSPS_DATA_ROOT": "/data", "MSPS_OUT_ROOT": "/data",
                       "MSPS_LOG_DIR": "/data/logs"}
    override = _source_env_sh(tmp_path / "override", {"MSPS_DATA_ROOT": "/data",
                                                      "MSPS_LOG_DIR": "/logs"})
    assert override["MSPS_LOG_DIR"] == "/logs"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_env_sh_names_the_variable_when_none_is_set(tmp_path):
    (tmp_path / "scripts" / "run").mkdir(parents=True)
    (tmp_path / "scripts" / "train.py").touch()
    shutil.copy(REPO / "scripts" / "run" / "env.sh", tmp_path / "scripts" / "run" / "env.sh")
    p = subprocess.run(["bash", "-c", "source scripts/run/env.sh"], cwd=tmp_path,
                       env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert p.returncode != 0 and "set MSPS_DATA_ROOT" in p.stderr


@pytest.mark.parametrize("seed", [1337, 1338, 2])
def test_fresh_start_offset_matches_the_paper_runs_draw(seed):
    """The paper runs drew each rank's offset with the global RNG right after
    random.seed(seed + rank); the dedicated Random must give the same numbers."""
    from training import fresh_start_offset
    n = 27_089_110_623 - 4096
    for rank in range(8):
        random.seed(seed + rank)
        assert fresh_start_offset(seed, rank, n, 1_000_000) == random.randint(0, min(1_000_000, n // 2))
