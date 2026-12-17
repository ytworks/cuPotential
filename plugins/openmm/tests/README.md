# The plugin's tests

Correctness tests of the plugin against stock OpenMM, and its benchmarks. Run
them from the root of the source tree, which enters the plugin's container by
itself (`./run_docker`, built from the `Dockerfile` there):

```sh
./run_test openmm_unit                   # build the plugin, then its tests
./run_test openmm_unit -k triclinic      # the same, with a pytest filter
./run_test openmm_sample                 # the solvated_systems sample
./run_test openmm_bench                  # the benchmarks
./run_test openmm_bench -k "dhfr and nvt and mixed"   # one system, ensemble, precision
./run_test --list-stages                 # every stage there is
```

The whole `openmm_unit` stage takes a few hours on one GPU, `openmm_sample` about
a minute, and `openmm_bench` about an hour. The docs site's
[Tests](https://docs.nvidia.com/cuda/cupotential/tests) page covers correctness
checks; the [Overview](https://docs.nvidia.com/cuda/cupotential#benchmarks)
contains benchmark results and instructions.

`NV_GPU=0 ./run_test ...` selects the first host GPU. GPU indices start at 0.
If `NV_GPU` is unset, all GPUs are available to the Docker container. The tests
fail at once if another process is using the GPU they run on.

> [!TIP]
> If the GPU disappears in the middle of the tests, with "Failed to initialize NVML:
> Unknown Error" or "No compatible CUDA device is available", the host probably ran
> `systemctl daemon-reload`. Set `CUPO_DOCKER_ADD_DEVICE_NODES=1` to have
> `./run_docker` also pass the GPUs' device nodes, which keeps them. See
> [The GPUs the container gets](https://docs.nvidia.com/cuda/cupotential/install#the-gpus-the-container-gets).

The stage list is the one this source tree was cut from, which has more than
this tree: a stage whose files are not here is listed with `#` and skipped,
saying "not available in this tree (no <file>)". `cupo_build` is one of them:
cupo is not built here, and `openmm_build` builds the plugin against cupo's
libraries in `build/` (from the release, see `plugins/openmm/run_build`).

## GPU validation

Use one idle NVIDIA GPU on a Linux host with the NVIDIA Container Toolkit.
Each command builds the matching plugin first. A fresh clone needs network
access to build the images and fetch the versioned runtime.

```bash
export NV_GPU=0
./run_test openmm_unit -k test_ccma
CUPO_OPENMM_VERSION=8.4.0 ./run_test openmm_unit -k test_ccma
./run_test openmm_unit
CUPO_OPENMM_VERSION=8.4.0 ./run_test openmm_unit
```

The first two commands each select 17 tests. These cover CCMA alone and with
SETTLE/SHAKE, the 1,024/1,025 graph boundary, constraint tolerance changes,
checkpoint replay, DHFR with AllBonds and HAngles, and both NPT barostats.
The tests compare against stock OpenMM and check constraint deviations per
bond. Single precision allows for final rounding of both stored positions.
The full suites include the existing HBonds, graph and fused-kernel tests.

For the DHFR test fixture, the plugin assigns 0 constraints to CCMA with
HBonds, 2,523 with AllBonds and 3,072 with HAngles on both supported releases.
Expect zero whole-step captures for the last two cases. The smaller chain
tests verify graph capture and replay through 1,024 CCMA constraints.

The boundary tests require exact restoration of the checkpoint, including
the Philox state. After stepping, they require bitwise agreement through
1,024 CCMA constraints. Beyond that boundary, repeated stock CUDA trajectories
can differ slightly from the same checkpoint. The 1,025-constraint test checks
positions, velocities, forces and energies numerically, checks the time and
step count exactly, and checks every bond in both runs against the original
constraint tolerance plus any final coordinate rounding.

### Measure throughput

See the [RTX PRO 6000 Blackwell measurements](../docs/blackwell-sm120.md)
for the 8.4.0 baseline, both new builds and the individual trials.

From a Git checkout with the original `fbfc4cb` commit available, run

```bash
NV_GPU=0 ./plugins/openmm/run_gpu_comparison
```

The script exports clean snapshots of `fbfc4cb` and the current `HEAD`.
It alternates the old 8.4.0 build and the new 8.4.0 and 8.6.1 builds for
three rounds on the same GPU with locked clocks. It prints the output path
under `plugins/openmm/build/comparison.*/` and retains both snapshots,
builds, commit IDs and measurements there. Allow several GB of free space
in addition to the Docker images. Uncommitted edits are excluded.

The report compares median mixed-precision NPT **ns/day** with the original
plugin for DHFR, TYK2, BACE, water_100k and ApoA1. Cellulose from the published
chart is absent from this checkout. A loss above 5% produces a warning.
A loss above 10% fails the comparison (exit 1). Missing, unlocked or
incompatible results fail validation (exit 2). The DHFR AllBonds and HAngles
rows report speedup relative to the matching stock OpenMM since the original
plugin could not integrate those systems. The comparison checks finite final
energies for both CCMA trajectories. It verifies that the candidate replays
whole-step graphs on HBonds when requested and never captures them for the
two large DHFR CCMA systems. These thresholds are local regression
targets. The published chart uses the original OpenMM 8.4.0 setup.

To recheck existing measurements, substitute the printed directory for
`$run` and select either candidate version.

```bash
out=plugins/openmm/build/bench-results
python3 plugins/openmm/compare_benchmarks.py "$run/base/$out" "$run/new/$out/openmm-8.6.1"
```

## What is skipped here, and why

- **Benchmark comparisons.** The benchmarks compare each measurement with
  committed reference numbers for the GPU it ran on, and this tree carries none.
  Each benchmark runs, records what it measured under
  `plugins/openmm/build/bench-results/openmm-<version>/`, and is skipped with "measured, not
  compared".
- **Datasets.** The tests over the solvated systems in `data/` run on every
  dataset that is there (`data/PROVENANCE.md`); a dataset that is not there is
  not tested. apoa1 and dhfr are OpenMM's own benchmark systems and are not in
  `data/`: the tests read them from your OpenMM installation
  (`share/openmm/examples/benchmarks/`, which conda-forge's `openmm` installs),
  and when it has none, download them once from OpenMM's GitHub repository into
  `.tmp/openmm-benchmarks/`, checked by SHA-256
  (`plugins/openmm/python/nv_openmm_plugin/_benchmark_systems.py`).
  With `CI` set they are not downloaded, and a missing file fails the test.
  `CUPO_OPENMM_BENCHMARKS_DIR` names another directory to read them from.

## The GPU clocks

The benchmarks lock the GPU's clocks for the session (`tests/gpu_clocks.py`, at
the values in `tests/hw_config.py`). That takes passwordless `sudo nvidia-smi`,
which the container has, and the `SYS_ADMIN` capability, which `./run_docker`
gives the container. When the clocks cannot be locked, the benchmarks fail,
saying so and how to fix it.

`CUPO_ALLOW_UNLOCKED_CLOCKS=1 ./run_test openmm_bench` runs them at whatever clocks
the GPU has instead. They measure and print, marked "clocks not locked", and are
skipped with "measured, not compared": an unlocked number is compared with
nothing, even where reference numbers exist.

## Testing the installed plugin

By default the tests test the plugin the tree built: `plugins/openmm/python/` and
`plugins/openmm/build/openmm-<series>/package/`. With `CUPO_TEST_INSTALLED=1` they test the plugin pip or
conda installed instead, which they import from wherever it was installed, and
`openmm_build` is skipped. Run them in the Docker environment, in the
`./run_docker bash` session that installed it.

After a pip install, the tests run with the Docker environment's Python, which
has pytest:

```bash
CUPO_OPENMM_VERSION=8.4.0 ./run_docker bash
pip install <the release's wheel>
CUPO_TEST_INSTALLED=1 ./run_test openmm_unit -k test_unit_conversion
```

After a conda install, the plugin is in the micromamba environment
`cupotential`, so the tests run in that environment, with `micromamba run`. The
environment needs pytest, which the install does not bring:

```bash
CUPO_OPENMM_VERSION=8.4.0 ./run_docker bash
micromamba create -y -n cupotential -c ./<the release's conda channel> -c conda-forge nv-openmm-plugin
micromamba install -y -n cupotential -c conda-forge pytest
CUPO_TEST_INSTALLED=1 micromamba run -n cupotential ./run_test openmm_unit -k test_unit_conversion
```

`-k test_unit_conversion` runs one short test module, in under a minute; without
`-k`, the whole stage takes a few hours. Outside Docker, the environment the
plugin is installed in needs pytest too.

The session's header says which plugin it tests, "installed" or "tree build",
with its module, its library directory and its version. With the variable set
and no installed plugin, or with the tree's build in its place, the session fails
at once, saying so. A test that needs the tree's own build skips, naming the
variable.
