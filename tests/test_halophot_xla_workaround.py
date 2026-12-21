"""The XLA CPU scheduler workaround for the JAX 0.10 small-thread-pool deadlock."""

from __future__ import annotations

import importlib.metadata
import os
import subprocess
import sys
from pathlib import Path

import pytest

from halophot import (
    _CPU_SCHEDULER_FLAG,
    _apply_cpu_scheduler_workaround,
    _jax_release,
    _xla_flags_with_cpu_scheduler_workaround,
)

FLAG = f"--{_CPU_SCHEDULER_FLAG}=false"


def _affected(jaxlib_version: str) -> bool:
    return (0, 4, 30) <= _jax_release(jaxlib_version) < (0, 11)


def test_flag_is_added_only_for_jaxlib_that_knows_it_and_is_older_than_011() -> None:
    for version in ("0.4.30", "0.9.0", "0.10.2"):
        assert _xla_flags_with_cpu_scheduler_workaround(None, version) == FLAG
    other = "--xla_cpu_enable_fast_math=false"
    added = _xla_flags_with_cpu_scheduler_workaround(other, "0.10.2")
    assert added == f"{other} {FLAG}"


def test_other_jaxlib_versions_are_left_alone() -> None:
    # 0.4.29 and older abort on the unknown flag; an unreadable version is not trusted.
    for version in ("0.4.29", "0.4.20", "", "0.11.0", "0.12.1", "1.0.0", "0.11.dev20260101"):
        assert _xla_flags_with_cpu_scheduler_workaround(None, version) is None


def test_a_scheduler_the_user_already_chose_is_never_overridden() -> None:
    for mine in (
        f"--{_CPU_SCHEDULER_FLAG}=true",
        f"--{_CPU_SCHEDULER_FLAG}=false",
        f"--{_CPU_SCHEDULER_FLAG}",
        "--xla_cpu_scheduler_type=CPU_SCHEDULER_TYPE_CONCURRENCY_OPTIMIZED",
    ):
        assert _xla_flags_with_cpu_scheduler_workaround(mine, "0.10.2") is None
    path = f"--xla_dump_to=/tmp/{_CPU_SCHEDULER_FLAG}"
    assert _xla_flags_with_cpu_scheduler_workaround(path, "0.10.2") == f"{path} {FLAG}"


def test_version_strings_are_parsed_leniently() -> None:
    assert _jax_release("0.10.2") == (0, 10, 2)
    assert _jax_release("0.10.2.dev20260617+abc") == (0, 10, 2)
    assert _jax_release("0.11rc1") == (0, 11)


@pytest.mark.parametrize("version", [None, "0.4.29", "0.4.30", "0.10.2", "0.11.2", "0.12.0"])
@pytest.mark.parametrize("before", [None, "--xla_cpu_enable_fast_math=false"])
def test_apply_edits_the_environment_by_jaxlib_version(
    monkeypatch: pytest.MonkeyPatch, version: str | None, before: str | None
) -> None:
    def fake_version(name: str) -> str:
        assert name == "jaxlib"
        if version is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    monkeypatch.setenv("XLA_FLAGS", before or "")
    if before is None:
        monkeypatch.delenv("XLA_FLAGS")

    _apply_cpu_scheduler_workaround()

    if version is not None and _affected(version):
        assert os.environ["XLA_FLAGS"] == (f"{before} {FLAG}" if before else FLAG)
    else:
        assert os.environ.get("XLA_FLAGS") == before


def _flags_after_bare_import(xla_flags: str | None) -> str:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        f"import sys; sys.path.insert(0, {src_dir!r}); "
        "import halophot, os; "
        "assert 'jax' not in sys.modules; "
        "print(os.environ.get('XLA_FLAGS', ''))"
    )
    env = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    if xla_flags is not None:
        env["XLA_FLAGS"] = xla_flags
    out = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True, env=env
    )
    return out.stdout.strip()


def test_bare_import_sets_the_flag_only_on_affected_jaxlib_and_does_not_import_jax() -> None:
    affected = _affected(importlib.metadata.version("jaxlib"))
    assert _flags_after_bare_import(None) == (FLAG if affected else "")
    mine = f"--{_CPU_SCHEDULER_FLAG}=true"
    assert _flags_after_bare_import(mine) == mine
    other = "--xla_cpu_enable_fast_math=false"
    assert _flags_after_bare_import(other) == (f"{other} {FLAG}" if affected else other)
