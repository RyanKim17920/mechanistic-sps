"""The gate runner's host fingerprint must work on hosts without /proc (macOS)."""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]


@pytest.fixture
def gates_run(monkeypatch):
    # gates/run.py edits sys.path on import; give it a copy that is dropped afterwards.
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("gates_run_under_test", REPO / "gates" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cpu_model_reads_the_model_name_line(gates_run, tmp_path):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nmodel name\t: Example CPU 9000\nflags\t\t: fpu\n")
    assert gates_run.cpu_model(cpuinfo) == "Example CPU 9000"


def test_cpu_model_without_a_model_name_line_is_none(gates_run, tmp_path):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\n")
    assert gates_run.cpu_model(cpuinfo) is None


def test_cpu_model_does_not_raise_without_proc(gates_run, tmp_path):
    name = gates_run.cpu_model(tmp_path / "missing")
    assert name is None or (isinstance(name, str) and name)
