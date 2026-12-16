# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA LangevinMiddle with coupled constraints, on both supported OpenMM series."""

import numpy as np
import openmm as mm
import openmm.app as app
import pytest

from conftest import record_observed
from test_barostat_checkpoint import _system as _npt_system
from test_fused_integrator import system_for
from test_integrator_checkpoint import _advance, _assert_equal, _environment, _rng_offset, _snapshot
from test_integrator_vs_stock import (
    CONSTRAINT_TOL, _constraints, _context, _errors, _masses,
    _plugin_integrator, _prepared, _stock_integrator, _stock_reference, _trajectory,
)


def _chains(count, combined):
    """Exactly count CCMA constraints, optionally alongside SETTLE and SHAKE.

    Every zigzag has two adjacent atoms of degree two, ruling out SHAKE stars.
    Many short chains keep the conditioning independent of the solver threshold.
    The external potential supplies nonzero forces without pair interactions.
    """
    if combined:
        system, xyz, _ = system_for("combined", water_count=5)
        force = system.getForce(0)
        positions = xyz.tolist()
    else:
        system = mm.System()
        force = mm.CustomExternalForce("0.5*k*(x*x+y*y+z*z)")
        force.addGlobalParameter("k", 3.)
        system.addForce(force)
        positions = []
    rng = np.random.default_rng(421)
    lengths = [4] * (count // 4)
    lengths[-1] += count % 4
    for length in lengths:
        origin = rng.uniform(-.5, .5, 3)
        for j in range(length+1):
            atom = system.addParticle(12.)
            positions.append(origin + [.12*j, .09*(j % 2), 0.])
            force.addParticle(atom, [])
            if j:
                system.addConstraint(atom-1, atom, .15)
    xyz = np.asarray(positions)
    # Give the velocity solver nonzero longitudinal components to remove.
    velocities = rng.normal(scale=.3, size=xyz.shape)
    velocities[_masses(system) == 0] = 0
    return system, xyz, velocities


def _assert_constraints(request, constraints, x, precision, tol, label):
    """Check each bond against the solver target plus its final coordinate rounding."""
    i, j, d = constraints
    deviation = np.abs(np.linalg.norm(x[i] - x[j], axis=1) / d - 1)
    limit = np.full_like(d, tol)
    if precision == "single":
        # CCMA tests the old bond vector plus the relative displacement. The
        # commit rounds each endpoint separately by at most half a float32 ulp
        # per component. Bound the resulting length error for this bond only.
        half_ulp = 0.5 * np.spacing(np.abs(x).astype(np.float32)).astype(np.float64)
        limit += np.linalg.norm(half_ulp[i] + half_ulp[j], axis=1) / d
    peak = np.argmax(deviation)
    record_observed(request, f"{label} bond error (target {tol:g})",
                    limit[peak], deviation[peak])
    worst = np.argmax(deviation - limit)
    assert deviation[worst] <= limit[worst], (
        f"{label} bond {i[worst]}-{j[worst]} deviation {deviation[worst]:.3e} "
        f"exceeds {limit[worst]:.3e} (solver target {tol:g})")


def _graph_counts(integrator):
    return (integrator.getWholeStepGraphCaptureCount(),
            integrator.getWholeStepGraphReplayCount())


def _assert_graph(integrator, expected, before=(0, 0)):
    captures, replays = _graph_counts(integrator)
    if expected:
        assert captures > before[0] and replays > before[1]
    else:
        assert (captures, replays) == (0, 0)


def _assert_trajectory(expected, observed, count, precision):
    """Compare states *after* stepping. Checkpoint restoration itself is exact."""
    if count <= 1024:
        _assert_equal(expected, observed)
        return
    # Above 1024, even stock CUDA LangevinMiddle can take a different number
    # of CCMA iterations from the identical state. Check absolute errors on
    # this short chain trajectory, keeping the time and step number exact.
    # Single precision rounds x at each commit. Velocity updates scale the
    # displacement correction by 1/dt. Allow 10x the one-step position budget
    # over the 80 steps following restart.
    single = precision == "single"
    x_tol, v_tol = (5e-6, 5e-4) if single else (1e-8, 5e-6)
    for a, b in zip(expected, observed, strict=True):
        assert all(np.isfinite(value).all() for value in (*a, *b))
        np.testing.assert_allclose(a[0], b[0], rtol=0, atol=x_tol)
        np.testing.assert_allclose(a[1], b[1], rtol=0, atol=v_tol)
        # The only force is -k*x (k <= 4.25), evaluated in float32.
        np.testing.assert_allclose(a[2], b[2], rtol=0, atol=4.25*x_tol + 1e-6)
        np.testing.assert_allclose(a[3:5], b[3:5], rtol=2e-6 if single else 2e-8, atol=0)
        assert a[5:] == b[5:]


@pytest.mark.parametrize("precision,compute", [
    ("single", "auto"), ("mixed", "fltflt"), ("mixed", "double")])
@pytest.mark.parametrize("count,combined", [(4, False), (1024, True), (1025, True)])
def test_ccma_solver_boundary(request, monkeypatch, plugin_dir, count, combined, precision, compute):
    """Check stock dynamics, forced graph settings, parameter refresh and restart.

    OpenMM CUDA has a one-workgroup solver through 1024 CCMA constraints.
    Larger systems need host convergence checks, even with capture requested.
    The water and hydrogen constraints must not count towards that limit.
    """
    monkeypatch.setenv("CUPO_PLUGIN_MIXED_COMPUTE", compute)
    system, x, v = _chains(count, combined)
    constraints = _constraints(system)
    stock = _stock_integrator(0., .001)
    ctx = _context(system, stock, precision)
    ctx.setPositions(x)
    ctx.setVelocities(v)
    stock.step(1)
    reference = _snapshot(ctx)
    del ctx, stock

    def run(path):
        _environment(monkeypatch, path)
        integ = _plugin_integrator(0., .001, 0, seed=931)
        context = _context(system, integ, precision)
        context.setPositions(x)
        context.setVelocities(v)
        integ.step(1)
        first = _snapshot(context)
        # A few single-precision ulps in position, amplified by 1/dt when
        # converting a constrained displacement back to a velocity.
        np.testing.assert_allclose(first[0], reference[0], rtol=0., atol=5e-7)
        np.testing.assert_allclose(first[1], reference[1], rtol=0., atol=5e-4)
        integ.step(72)
        warm = _snapshot(context)
        expect_graph = path == "whole-batch" and count <= 1024
        _assert_graph(integ, expect_graph)

        integ.setConstraintTolerance(1e-6)
        integ.setTemperature(275.)
        integ.setFriction(2.)
        integ.setStepSize(.0015)
        integ.setComFrequency(7)
        context.setParameter("k", 4.25)
        context.setStepCount(10003)
        saved = _snapshot(context)
        checkpoint = context.createCheckpoint()
        resumed = _advance(context, integ)
        assert resumed[-1][6] == 10003 + 80
        assert resumed[-1][5] == pytest.approx(73*.001 + 80*.0015, abs=1e-12)
        context.loadCheckpoint(checkpoint)
        _assert_equal([saved], [_snapshot(context)])
        restored = context.createCheckpoint()
        assert restored[_rng_offset(restored):] == checkpoint[_rng_offset(checkpoint):]
        # Counters span the whole Context. Verify a new capture after restart.
        before = _graph_counts(integ)
        repeated = _advance(context, integ)
        _assert_trajectory(resumed, repeated, count, precision)
        _assert_graph(integ, expect_graph, before)
        for state in (first, warm):
            _assert_constraints(request, constraints, state[0], precision, CONSTRAINT_TOL,
                                f"{path} {state[6]}")
        for label, states in (("run", resumed), ("restart", repeated)):
            for state in states:
                _assert_constraints(request, constraints, state[0], precision, 1e-6,
                                    f"{path} {label} {state[6]}")
        return [first, warm, *resumed]

    _assert_trajectory(run("eager"), run("whole-batch"), count, precision)


@pytest.mark.parametrize("precision", ["single", "mixed"])
@pytest.mark.parametrize("mode", [app.AllBonds, app.HAngles], ids=["AllBonds", "HAngles"])
def test_ccma_dhfr(request, plugin_dir, monkeypatch, mode, precision):
    """Use the existing deterministic test's stock spread and identical nv forces."""
    _environment(monkeypatch, "whole-batch")
    system, x, v = _prepared("dhfr", constraints=mode)
    ref, _, tolerance = _stock_reference(system, x, v, precision, .002)
    got, graph = _trajectory(system, x, v, precision, .002, plugin=True)
    assert graph == (0, 0)
    for key, error in _errors(got, ref, x).items():
        record_observed(request, key, tolerance[key], error)
        assert error <= tolerance[key], f"{key} relative error {error} > {tolerance[key]}"
    _assert_constraints(request, _constraints(system), got["x"], precision, CONSTRAINT_TOL, "DHFR")


@pytest.mark.parametrize("precision", ["single", "mixed"])
@pytest.mark.parametrize("barostat", ["plugin", "stock"])
def test_ccma_npt(request, monkeypatch, plugin_dir, precision, barostat):
    """A constrained molecule must survive accepted moves and subsequent replay."""
    _environment(monkeypatch, "whole-batch")
    system, x, v = _npt_system(719, barostat)
    # Three consecutive orthogonal edges of the cubic lattice form one chain.
    for i, j in [(0, 1), (1, 5), (5, 21)]:
        system.addConstraint(i, j, .7)
    integ = _plugin_integrator(1., .001, 7, seed=821)
    context = _context(system, integ, precision)
    context.setPositions(x)
    context.setVelocities(v)
    initial = context.getState().getPeriodicBoxVolume()
    integ.step(140)
    final = context.getState().getPeriodicBoxVolume()
    assert final != initial
    _assert_graph(integ, True)
    state = _snapshot(context)
    assert all(np.isfinite(value).all() for value in state)
    assert state[6] == 140
    _assert_constraints(request, _constraints(system), state[0], precision, CONSTRAINT_TOL, "NPT")
