# OpenMM throughput on RTX PRO 6000 Blackwell Server Edition

On this GPU the OpenMM 8.6.1 build retained at least 98.0% of the original
plugin's median throughput on each of the five available HBonds systems.
The largest speedup over stock OpenMM 8.6.1 was 3.96× on TYK2. The
[published chart](cupotential-openmm.png) reports up to 3.95× for the
original 8.4.0 build on this GPU model. Cellulose is absent from the
checkout, so this run covers five of the chart's six systems.

## Mixed-precision NPT

Each speed is the median plugin throughput in ns/day across three runs.
Changes compare the candidate to the original plugin on the same GPU.
Speedups are medians of the three paired plugin/stock ratios, each with
the matching OpenMM version. They can differ from a ratio of medians.

| HBonds system | Original 8.4.0 | New 8.4.0 | Change | vs stock | New 8.6.1 | Change | vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DHFR | 5,158 | 5,135 | −0.45% | 3.60× | 5,163 | +0.10% | 3.45× |
| TYK2 | 3,907 | 3,967 | +1.54% | 4.06× | 3,915 | +0.20% | 3.96× |
| BACE | 3,086 | 3,049 | −1.20% | 4.06× | 3,026 | −1.94% | 3.81× |
| Water 100k | 2,423 | 2,370 | −2.19% | 3.31× | 2,416 | −0.29% | 3.40× |
| ApoA1 | 2,229 | 2,214 | −0.67% | 3.43× | 2,224 | −0.22% | 3.44× |

## DHFR with coupled constraints

The original integrator rejected these systems. Throughput is in ns/day.

| Constraints | OpenMM | Plugin | Stock | Speedup |
| --- | --- | ---: | ---: | ---: |
| AllBonds | 8.4.0 | 1,137 | 763.0 | 1.48× |
| HAngles | 8.4.0 | 923.3 | 663.5 | 1.37× |
| AllBonds | 8.6.1 | 1,145 | 785.2 | 1.45× |
| HAngles | 8.6.1 | 936.7 | 674.2 | 1.39× |

Both CCMA systems had finite final energies for the plugin and stock
OpenMM in every run. Whole-step graph counters confirmed the intended
path in all 42 candidate runs. Each HBonds run had 3 captures and 5,930
replays. AllBonds and HAngles exceeded the 1,024-constraint limit and had
zero whole-step captures and replays. The original build omitted counters.

On SM 120, `cuobjdump --dump-resource-usage` reported the same register,
stack and local memory usage for the fused Langevin kernels across all
three builds. All eight float and float-float variants used zero stack and
local bytes.

## Reproduction

The [57 paired measurements](blackwell-sm120.csv) come from
[`run_gpu_comparison`](../run_gpu_comparison) using `fbfc4cb` as the
baseline and `67a3c7c` as the candidate. Each round measured the baseline,
new 8.4.0 and new 8.6.1 on the same dedicated GPU in that order.
Other GPUs on the host ran correctness tests concurrently.

- Linux x86-64, CUDA 13.4.3, driver 595.112.07, SM 120.
- Clock targets were 2,302 MHz graphics and 12,481 MHz memory.
  Measured median graphics clocks under load ranged from 2,272 to 2,302 MHz.
- LangevinMiddle at 300 K, 4 fs, hydrogen mass repartitioned to 1.5 Da,
  constraint tolerance 1e-5. Stock OpenMM used deterministic forces.
- Each timing used 500 warmup steps followed by 3,000-step samples until
  two consecutive timings agreed within 5%.

The [validation guide](../tests/README.md#measure-throughput) describes
the command, comparison thresholds and output files.
