# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the OpenMM build and loader, independent of a CUDA installation."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

PLUGIN = Path(__file__).resolve().parents[1] / "plugins" / "openmm"


def _openmm(version, core):
    return SimpleNamespace(version=SimpleNamespace(short_version=version),
                           Platform=SimpleNamespace(getOpenMMVersion=lambda: core))


@pytest.fixture
def layout(monkeypatch):
    monkeypatch.syspath_prepend(str(PLUGIN / "python"))
    from nv_openmm_plugin import _binary_layout
    return _binary_layout


def _stage(root, series):
    runtime = root / "runtime"
    runtime.mkdir(exist_ok=True)
    (runtime / "libcupo.so").write_bytes(b"runtime")
    (runtime / "runtime_build.json").write_text(json.dumps(dict(
        library_sha256=hashlib.sha256(b"runtime").hexdigest(),
        cuda_min="13.4", cuda_max="13.5", cufft_min="12.4", cufft_max="12.5")))
    build = root / "build" / f"openmm-{series}"
    cuda = build / "cpp/platforms/cuda"
    cuda.mkdir(parents=True)
    (build / "plugin_build.json").write_text(json.dumps(dict(
        cuda_min="13.4", openmm_series=series)))
    pkg = build / "package/python/nv_openmm_plugin"
    lib = pkg / "lib"
    lib.mkdir(parents=True)
    (lib / "libcupo.so.0").write_bytes(b"runtime")
    for folder in (lib, cuda):
        (folder / "libOpenMMNvidiaCUDA.so").write_bytes(series.encode())
    subprocess.run([sys.executable, str(PLUGIN / "write_package_metadata.py"),
                    "--runtime-dir", str(runtime), "--build-dir", str(build),
                    "--plugin-root", str(build / "package")], check=True)
    return pkg


def test_separate_builds(tmp_path, layout):
    interface = tmp_path / "cpp/swig/NvPlugin.i"
    interface.parent.mkdir(parents=True)
    interface.touch()
    source = tmp_path / "python/nv_openmm_plugin"
    old = _stage(tmp_path, "8.4")
    new = _stage(tmp_path, "8.6")
    for pkg, version, core, upper in [(old, "8.4.0", "8.4", "8.5"),
                                      (new, "8.6.1", "8.6.1", "8.7")]:
        series = version.rsplit(".", 1)[0]
        requirements = (pkg.parent.parent / "runtime-requirements.txt").read_text()
        assert f"openmm[cuda13]>={series},<{upper}" in requirements.splitlines()
        metadata = json.loads((pkg / "runtime_build.json").read_text())
        assert (metadata["openmm_series"], metadata["openmm_max"]) == (series, upper)
        mm = _openmm(version, core)
        assert layout(mm, source) == layout(mm, pkg) == (pkg / "lib", pkg)

    with pytest.raises(RuntimeError, match="built for OpenMM 8.4, running 8.6"):
        layout(_openmm("8.6.1", "8.6.1"), old)
    with pytest.raises(RuntimeError, match="disagree"):
        layout(_openmm("8.4.0", "8.6.1"), source)
    with pytest.raises(RuntimeError, match="Build the plugin for OpenMM 8.5"):
        layout(_openmm("8.5.0", "8.5"), source)


def test_direct_cmake_layout(tmp_path, layout):
    interface = tmp_path / "cpp/swig/NvPlugin.i"
    interface.parent.mkdir(parents=True)
    interface.touch()
    source = tmp_path / "python/nv_openmm_plugin"
    build = tmp_path / "build"
    build.mkdir()
    metadata = build / "plugin_build.json"
    metadata.write_text('{"openmm_series": "8.6"}')
    assert layout(_openmm("8.6.1", "8.6.1"), source) == (build / "cpp", build / "cpp/swig")
    with pytest.raises(RuntimeError, match="built for OpenMM 8.6"):
        layout(_openmm("8.4.0", "8.4"), source)
    metadata.write_text("{}")
    with pytest.raises(RuntimeError, match="unknown"):
        layout(_openmm("8.6.1", "8.6.1"), source)
