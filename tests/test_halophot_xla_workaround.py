"""The XLA CPU scheduler workaround for the JAX 0.10 small-thread-pool deadlock."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import jax

from halophot import (
    _CPU_SCHEDULER_FLAG,
    _jax_release,
    _xla_flags_with_cpu_scheduler_workaround,
)

FLAG = f"--{_CPU_SCHEDULER_FLAG}=false"


def test_flag_is_added_for_jax_010_and_older() -> None:
    assert _xla_flags_with_cpu_scheduler_workaround(None, "0.10.2") == FLAG
    assert _xla_flags_with_cpu_scheduler_workaround("", "0.9.0") == FLAG
    other = "--xla_cpu_enable_fast_math=false"
    added = _xla_flags_with_cpu_scheduler_workaround(other, "0.10.2")
    assert added == f"{other} {FLAG}"


def test_newer_jax_is_left_alone() -> None:
    for version in ("0.11.0", "0.12.1", "1.0.0", "0.11.dev20260101"):
        assert _xla_flags_with_cpu_scheduler_workaround(None, version) is None


def test_a_flag_the_user_already_set_is_never_overridden() -> None:
    for value in ("true", "false"):
        mine = f"--{_CPU_SCHEDULER_FLAG}={value}"
        assert _xla_flags_with_cpu_scheduler_workaround(mine, "0.10.2") is None


def test_version_strings_are_parsed_leniently() -> None:
    assert _jax_release("0.10.2") == (0, 10, 2)
    assert _jax_release("0.10.2.dev20260617+abc") == (0, 10, 2)
    assert _jax_release("0.11rc1") == (0, 11)


def test_the_flag_reaches_the_environment_on_affected_jax() -> None:
    if _jax_release(jax.__version__) >= (0, 11):
        return
    assert _CPU_SCHEDULER_FLAG in os.environ.get("XLA_FLAGS", "")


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


def test_bare_import_keeps_user_flags_and_does_not_import_jax() -> None:
    mine = f"--{_CPU_SCHEDULER_FLAG}=true"
    assert _flags_after_bare_import(mine) == mine
    other = "--xla_cpu_enable_fast_math=false"
    after = _flags_after_bare_import(other)
    assert after.startswith(other)
    assert (FLAG in after) == (_jax_release(jax.__version__) < (0, 11))
