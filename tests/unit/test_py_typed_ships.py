"""The ``py.typed`` marker is in the wheel, which is the only place it does any work.

A type checker reads it from the installed package. A marker that is in the repository and not in the wheel
leaves every caller unchecked, and nothing says so. It is declared as package data, and recent versions of
``setuptools`` also pack it undeclared, so what is asked here is the result: is it in the wheel?

The wheel is built from a copy: ``setuptools`` stages into ``build/`` and removes nothing from it, so a
build in place could pack a file the tree no longer has.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from importlib import metadata
from pathlib import Path

import cogno_vox

ROOT = Path(__file__).resolve().parents[2]


def _backend_is_here() -> bool:
    """Is a build backend newer than the oldest one ``pyproject.toml`` accepts installed? If not, pip
    fetches one for the build."""
    try:
        return int(metadata.version("setuptools").split(".")[0]) >= 78 and bool(metadata.version("wheel"))
    except metadata.PackageNotFoundError:
        return False


def test_the_marker_is_inside_the_built_wheel(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(ROOT / name, source)
    shutil.copytree(ROOT / "cogno_vox", source / "cogno_vox", ignore=shutil.ignore_patterns("__pycache__"))
    built = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-cache-dir",
         *(["--no-build-isolation", "--no-index"] if _backend_is_here() else []),
         "-w", str(tmp_path / "wheel"), str(source)],
        capture_output=True, text=True, timeout=600)
    assert built.returncode == 0, f"no wheel, so nothing was measured:\n{built.stdout}{built.stderr}"

    (wheel,) = (tmp_path / "wheel").glob("*.whl")
    assert wheel.name.startswith(f"cogno_vox-{cogno_vox.__version__}-")
    assert "cogno_vox/py.typed" in zipfile.ZipFile(wheel).namelist()
