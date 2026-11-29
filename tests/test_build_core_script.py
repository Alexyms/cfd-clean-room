"""``scripts/build_core.sh`` reads ``CFD_CORE_CUDA`` as CMake does (prompt 98b).

The script runs against stand-ins for ``cmake``, ``ctest`` and the Python it
installs into, which log their arguments, so that what it hands CMake is read
without building the core.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_core.sh"
DEFAULT_NVCC = "/usr/local/cuda-13.3/bin/nvcc"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="the script is run by bash on Linux (WSL2 and CI)",
)

TRUE_VALUES = ["ON", "on", "On", "1", "TRUE", "true", "YES", "yes", "Y", "y"]
FALSE_VALUES = ["OFF", "off", "0", "FALSE", "false", "NO", "no", "N", "n", ""]
REFUSED_VALUES = ["maybe", "2", "ONN", "enable", "OFF ", "-1"]


def _stub(path: Path) -> None:
    """An executable that appends its name and arguments to ``$STUB_LOG``."""
    path.write_text(
        '#!/usr/bin/env bash\necho "$(basename "$0") $*" >> "$STUB_LOG"\n',
        encoding="utf-8",
    )
    path.chmod(0o755)


def _run(
    tmp_path: Path, value: str | None, nvcc: str | None = None
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the script with CFD_CORE_CUDA set to VALUE; its result and stub log."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name in ("cmake", "ctest", "python"):
        _stub(bin_dir / name)
    log = tmp_path / "stub.log"
    log.write_text("", encoding="utf-8")
    env = {
        key: v
        for key, v in os.environ.items()
        if key not in ("CFD_CORE_CUDA", "CFD_CORE_NVCC")
    }
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    env["STUB_LOG"] = str(log)
    env["CFD_CORE_BUILD"] = str(tmp_path / "build")
    if value is not None:
        env["CFD_CORE_CUDA"] = value
    if nvcc is not None:
        env["CFD_CORE_NVCC"] = nvcc
    done = subprocess.run(
        ["bash", str(SCRIPT), str(bin_dir / "python")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return done, log.read_text(encoding="utf-8").splitlines()


def _configure_line(log: list[str]) -> str:
    """The configure call, the first one CMake is given."""
    configure = [line for line in log if line.startswith("cmake -S")]
    assert len(configure) == 1
    return configure[0]


@pytest.mark.unit
@pytest.mark.parametrize("value", TRUE_VALUES)
def test_every_true_value_turns_cuda_on_and_names_the_compiler(
    tmp_path: Path, value: str
) -> None:
    """A value CMake reads as true gives ON and the compiler's full path."""
    done, log = _run(tmp_path, value, nvcc="/toolkit/bin/nvcc")
    assert done.returncode == 0, done.stderr
    line = _configure_line(log)
    assert "-DCFD_CORE_CUDA=ON" in line.split()
    assert "-DCMAKE_CUDA_COMPILER=/toolkit/bin/nvcc" in line.split()


@pytest.mark.unit
def test_the_compiler_defaults_to_the_toolkit_of_record(tmp_path: Path) -> None:
    """Without CFD_CORE_NVCC the path is the one the script's header names."""
    done, log = _run(tmp_path, "1")
    assert done.returncode == 0, done.stderr
    assert f"-DCMAKE_CUDA_COMPILER={DEFAULT_NVCC}" in _configure_line(log).split()


@pytest.mark.unit
@pytest.mark.parametrize("value", FALSE_VALUES)
def test_every_false_value_and_an_unset_option_turn_cuda_off(
    tmp_path: Path, value: str
) -> None:
    """A value CMake reads as false gives OFF and no compiler argument."""
    done, log = _run(tmp_path, value, nvcc="/toolkit/bin/nvcc")
    assert done.returncode == 0, done.stderr
    words = _configure_line(log).split()
    assert "-DCFD_CORE_CUDA=OFF" in words
    assert not any(w.startswith("-DCMAKE_CUDA_COMPILER") for w in words)


@pytest.mark.unit
def test_an_unset_option_turns_cuda_off(tmp_path: Path) -> None:
    """The default is OFF, as CI builds it."""
    done, log = _run(tmp_path, None)
    assert done.returncode == 0, done.stderr
    assert "-DCFD_CORE_CUDA=OFF" in _configure_line(log).split()


def _install_line(log: list[str]) -> str:
    """The pip install of the Python module, the one call the Python stand-in logs."""
    install = [line for line in log if line.startswith("python -m pip install")]
    assert len(install) == 1
    return install[0]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "option"), [("ON", "ON"), ("0", "OFF"), (None, "OFF")]
)
def test_the_python_module_is_built_with_the_same_option(
    tmp_path: Path, value: str | None, option: str
) -> None:
    """pip hands scikit-build-core CTest's option, and under ON the same compiler.

    Prompt 99: solver.backend: cuda reads _cfdcore.cuda_device(), which answers
    from the device module only when the Python module is built with
    CFD_CORE_CUDA, so the two builds cannot disagree.
    """
    done, log = _run(tmp_path, value, nvcc="/toolkit/bin/nvcc")
    assert done.returncode == 0, done.stderr
    words = _install_line(log).split()
    assert f"--config-settings=cmake.define.CFD_CORE_CUDA={option}" in words
    compiler = "--config-settings=cmake.define.CMAKE_CUDA_COMPILER=/toolkit/bin/nvcc"
    assert (compiler in words) == (option == "ON")


@pytest.mark.unit
@pytest.mark.parametrize("value", REFUSED_VALUES)
def test_any_other_value_is_refused_by_name_before_cmake_runs(
    tmp_path: Path, value: str
) -> None:
    """The script exits 1, names the option and the value, and builds nothing."""
    done, log = _run(tmp_path, value)
    assert done.returncode == 1
    assert "CFD_CORE_CUDA" in done.stderr
    assert repr(value)[1:-1] in done.stderr
    assert log == []
