<p align="center">
  <img src="docs/cupotential-openmm.png" alt="Bar chart: the speedup of OpenMM 8.4.0 with cuPotential over stock OpenMM, NPT in mixed precision, for six systems of 24k to 409k atoms on seven NVIDIA GPUs (RTX PRO 6000 Blackwell Server, L40S, A10, T4, B200, H100 PCIe and A100 PCIe). The largest speedup on each GPU is between 2.64x and 3.99x." width="720">
</p>

# NVIDIA cuPotential -- OpenMM Plugin

The cuPotential OpenMM plugin accelerates OpenMM's nonbonded forces with
cuPotential on NVIDIA GPUs. It connects the cuPotential library to an OpenMM
simulation through replacements for `NonbondedForce`, `CustomNonbondedForce`,
`LangevinMiddleIntegrator`, and `MonteCarloBarostat`.

**[cuPotential documentation](https://docs.nvidia.com/cuda/cupotential)** contains
installation instructions, examples, API guides, theory, and benchmarks.

- [Installation](https://docs.nvidia.com/cuda/cupotential/install)
- [OpenMM NonbondedForce: standard and custom interactions](https://docs.nvidia.com/cuda/cupotential/nonbonded-force)
- [C API (Experimental)](https://docs.nvidia.com/cuda/cupotential/c-api/getting-started)
- [Releases](https://github.com/NVIDIA/cuPotential/releases)

cuPotential is in early-access mode. Its C API is experimental: expect breaking
changes, including to its structure, in upcoming releases.

## Source builds

The source tree defaults to OpenMM **8.6.1**. The published NVIDIA 0.3.5
binaries target OpenMM 8.4. Build this branch for the new integrator behavior
on either version. Run these commands from the repository root on Linux with
Docker, the NVIDIA Container Toolkit and a GPU driver compatible with the
CUDA version in `.cuda-version`.

```bash
NV_GPU=0 ./run_test openmm_build
NV_GPU=0 CUPO_OPENMM_VERSION=8.4.0 ./run_test openmm_build
```

The first build downloads the cuPotential runtime and checks its SHA-256.
The launchers use separate Docker tags and build directories for each ABI.
Use the same `CUPO_OPENMM_VERSION` for building, testing and running samples.
The loader checks the Python and linked OpenMM versions before loading the
plugin libraries. Both builds can coexist in one checkout.

| OpenMM | Build and package inputs | Wheel build tag | OpenMM dependency |
| --- | --- | --- | --- |
| 8.6.1 | `plugins/openmm/build/openmm-8.6/package` | `1omm86` | `>=8.6,<8.7` |
| 8.4.0 | `plugins/openmm/build/openmm-8.4/package` | `1omm84` | `>=8.4,<8.5` |

To create a wheel after the build, run the matching command. Install the
specific wheel in a clean Python 3.12 environment. Both builds share a
package version. Each staged directory also contains its own conda recipe.

```bash
./run_docker python3 -m pip wheel --no-deps plugins/openmm/build/openmm-8.6/package -w plugins/openmm/build/wheels
CUPO_OPENMM_VERSION=8.4.0 ./run_docker python3 -m pip wheel --no-deps plugins/openmm/build/openmm-8.4/package -w plugins/openmm/build/wheels
```

## Coupled constraints and whole-step CUDA graphs

`nv_openmm_plugin.LangevinMiddleIntegrator` selects the solver from the
system's constraint connectivity. Independent SETTLE and SHAKE groups,
including the usual rigid-water and HBonds systems, retain the fused kernels.
When coupled constraints require CCMA, as in many AllBonds and HAngles systems,
OpenMM's CUDA routines apply all velocity and position constraints between
the plugin's integration stages. Both single and mixed precision are supported.

The plugin's isotropic barostat keeps molecules rigid. Its fourth argument
remains `seed`. For the additional `scaleMoleculesAsRigid` option in OpenMM 8.6,
use the stock barostat.

Whole-step graph capture requires one GPU and a supported force set. Eligible
forces include the plugin's standard nonbonded force without a cutoff
expression, harmonic bonds and angles, periodic torsions, custom external
forces and at most one stock or plugin isotropic Monte Carlo barostat.
With more than 1,024 CCMA constraints, OpenMM checks convergence on the host,
so the integrator disables whole-step capture even when explicitly requested.
Separate nonbonded graphs remain available. The integrator's
`getWholeStepGraphCaptureCount()` and `getWholeStepGraphReplayCount()`
report actual use.

For systems using the multi-block CCMA solver, repeated integrations from
the same checkpoint may differ slightly, as with stock OpenMM on CUDA.
The checkpoint preserves the integrator's random seed and step counter.

### Preparing constrained systems

OpenMM 8.6 can retry a minimization step on the CPU when the CUDA gradient
overflows. A system containing CUDA-only plugin forces cannot create that
CPU context. For difficult starting structures, relax the original OpenMM
system before converting the forces. For freshly solvated TIP3P boxes the
GPU tests use a less stiff restraint during minimization, then restore the
original tolerance and project the coordinates before dynamics.

```python
integrator = context.getIntegrator()
tol = integrator.getConstraintTolerance()
try:
    integrator.setConstraintTolerance(1e-3)
    openmm.LocalEnergyMinimizer.minimize(context, maxIterations=200)
finally:
    integrator.setConstraintTolerance(tol)
context.applyConstraints(tol)
```

See [GPU validation](tests/README.md#gpu-validation) for correctness and
performance checks. The chart above shows the original 8.4.0 benchmarks.

## Licensing

See [LICENSE](LICENSE) for the component licensing overview and links to the
full license texts.
