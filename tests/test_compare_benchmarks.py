# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of the published-tree benchmark comparison."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins" / "openmm"))
import compare_benchmarks as bench  # noqa: E402


def _write(root, version, speeds, names=("dhfr",), **overrides):
    config = dict.fromkeys(bench.MATCH, 1)
    config.update(openmm_version=version, barostat=True, gpu_uuid="GPU-a", warnings=[])
    config.update(overrides)
    for group, _, folder in bench.golden_runs.GROUPS:
        for i, speed in enumerate(speeds):
            cells = {}
            for name in names:
                if (name == "bace") != (group == "triclinic"):
                    continue
                cells[name] = dict(plugin_ns_per_day=speed, stock_ns_per_day=50,
                                   speedup_step=speed / 50)
                if name in bench.CCMA:
                    cells[name]["fixture"] = {"constraints": bench.CCMA[name]}
            if cells:
                path = root / folder / "GPU" / str(i) / "npt.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(dict(config=dict(config, bench_group=group),
                                                mixed=cells)))


def test_ccma_is_reported_against_stock_only(tmp_path, capsys):
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "8.4.0", [100] * 3, bench.HBONDS)
    _write(new, "8.6.1", [100] * 3, (*bench.HBONDS, *bench.CCMA))
    assert bench.main([str(old), str(new)]) == 0
    report = capsys.readouterr().out
    assert "bace" in report and "dhfr_hangles" in report and "dhfr_allbonds" in report
    assert report.count("CCMA") == 2 and "2.00x" in report


@pytest.mark.parametrize("median,status", [(95, "OK"), (94, "WARN"), (90, "WARN"), (89, "FAIL")])
def test_median_gate_on_existing_system(tmp_path, capsys, median, status):
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "8.4.0", [100, 100, 1])
    _write(new, "8.6.1", [median, 500, median])
    assert bench.main([str(old), str(new), "--systems", "dhfr"]) == int(status == "FAIL")
    assert status in capsys.readouterr().out


@pytest.mark.parametrize("overrides", [
    {"gpu_uuid": "GPU-b"}, {"graphics_clock_mhz": 2}, {"production_steps": 2},
    {"warnings": ["clocks not locked"]}, {"speeds": [100, 100]}, {"speeds": [float("nan")] * 3},
])
def test_invalid_measurements_cannot_pass(tmp_path, overrides):
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "8.4.0", [100] * 3)
    _write(new, "8.6.1", **{"speeds": [100] * 3, **overrides})
    with pytest.raises(SystemExit) as exc:
        bench.main([str(old), str(new), "--systems", "dhfr"])
    assert exc.value.code == 2
