#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Compare locked-clock runs from two bench-results/openmm-<version> directories.

The release has no CCMA baseline. Report those cases against the candidate's
stock OpenMM and gate only the original systems on plugin throughput.
"""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "tests"))
import golden_runs  # noqa: E402

HBONDS = ("dhfr", "tyk2", "bace", "water_100k", "apoa1")
CCMA = {"dhfr_allbonds": "AllBonds", "dhfr_hangles": "HAngles"}
MATCH = ("gpu_uuid", "graphics_clock_mhz", "memory_clock_mhz", "driver_version",
         "cuda_version", "warmup_steps", "production_steps", "npt_box_safety",
         "stock_deterministic_forces", "cuda_graph", "whole_step_graph_requested",
         "whole_step_batch_requested", "integrator_graph", "bonded_schedule", "clear_parallel")


def check_candidate(name, cell, cfg):
    """Check the actual integration path as well as the throughput."""
    graph = cell["whole_step_graph"]
    captured, replayed = graph["captures"], graph["replays"]
    if name in CCMA:
        if cell["fixture"]["constraints"] != CCMA[name]:
            raise ValueError(f"wrong constraint mode for {name}")
        for engine in ("plugin", "stock"):
            if not math.isfinite(cell["validation"][f"{engine}_final_energy_kj_mol"]):
                raise ValueError(f"nonfinite {engine} energy for {name}")
    if cfg["whole_step_graph_requested"] and name in HBONDS:
        if captured <= 0 or replayed <= 0:
            raise ValueError(f"missing whole-step graph replay for {name}")
    elif captured != 0 or replayed != 0:
        raise ValueError(f"unexpected whole-step graph for {name}")


def measurements(root, systems, ensemble, precision, *, candidate=False):
    """Require comparable runs, including when results span benchmark groups."""
    samples = {name: [] for name in systems}
    settings = set()
    versions = set()
    for group, _, folder in golden_runs.GROUPS:
        for path in sorted((root / folder).glob(f"*/*/{ensemble}.json")):
            data = json.loads(path.read_text())
            cells = data.get(precision, {})
            selected = samples.keys() & cells.keys()
            if not selected:
                continue
            cfg = data["config"]
            if cfg["bench_group"] != group or cfg["barostat"] != (ensemble == "npt"):
                raise ValueError(f"{path}: wrong benchmark group or ensemble")
            if ("clocks not locked" in cfg["warnings"] or not cfg["gpu_uuid"]
                    or min(cfg["graphics_clock_mhz"], cfg["memory_clock_mhz"]) <= 0):
                raise ValueError(f"{path}: need an identified GPU with locked clocks")
            settings.add(tuple(cfg[key] for key in MATCH))
            versions.add(cfg["openmm_version"])
            for name in selected:
                cell = cells[name]
                # The published 8.4.0 baseline lacks the graph counters.
                if candidate:
                    check_candidate(name, cell, cfg)
                values = (cell["plugin_ns_per_day"], cell["stock_ns_per_day"],
                          cell["speedup_step"])
                if not all(math.isfinite(x) and x > 0 for x in values):
                    raise ValueError(f"{path}: invalid timing for {name}")
                samples[name].append(values)
    for name, runs in samples.items():
        if len(runs) < 3:
            raise ValueError(f"{root}: need at least 3 {name}-{precision}-{ensemble} "
                             f"runs, found {len(runs)}")
    if len(versions) != 1 or len(settings) != 1:
        raise ValueError(f"{root}: mixed OpenMM versions, GPUs or benchmark settings")
    medians = {name: tuple(map(golden_runs.median, zip(*runs)))
               for name, runs in samples.items()}
    return versions.pop(), settings.pop(), medians


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--ensemble", choices=("npt", "nvt"), default="npt")
    parser.add_argument("--precision", choices=("mixed", "single"), default="mixed")
    parser.add_argument("--systems", nargs="+", choices=(*HBONDS, *CCMA),
                        default=(*HBONDS, *CCMA), help="Only compare the listed systems")
    args = parser.parse_args(argv)
    if args.baseline.resolve() == args.candidate.resolve():
        parser.error("baseline and candidate must be distinct")
    original = [s for s in args.systems if s in HBONDS]
    if not original:
        parser.error("select at least one HBonds system for comparison")
    try:
        before, old, base = measurements(args.baseline, original, args.ensemble, args.precision)
        after, new, candidate = measurements(args.candidate, args.systems, args.ensemble,
                                             args.precision, candidate=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(f"cannot compare measurements: {exc}")
    different = [key for key, a, b in zip(MATCH, old, new) if a != b]
    if different:
        parser.error("mismatched settings: " + ", ".join(different))

    print(f"OpenMM {before} -> {after}, {args.precision} {args.ensemble}, {new[0]}")
    print("Median ns/day         baseline  candidate     stock   vs stock   change")
    failed = False
    for name, (plugin, stock, speedup) in candidate.items():
        baseline, change = "-", "CCMA"
        if name in base:
            reference = base[name][0]
            baseline = f"{reference:.2f}"
            delta = (plugin - reference) / reference
            status = "FAIL" if delta < -0.10 else "WARN" if delta < -0.05 else "OK"
            failed |= status == "FAIL"
            change = f"{delta:+.2%} {status}"
        print(f"{name:20} {baseline:>9} {plugin:10.2f} {stock:9.2f} {speedup:9.2f}x   {change}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
