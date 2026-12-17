# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate runtime/compiler compatibility and derive wheel/conda requirements."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--runtime-dir', type=Path, required=True)
parser.add_argument('--plugin-root', type=Path, required=True)
parser.add_argument('--build-dir', type=Path)
args = parser.parse_args()
metadata = json.loads((args.runtime_dir/'runtime_build.json').read_text())
library = args.runtime_dir/'libcupo.so'
if hashlib.sha256(library.read_bytes()).hexdigest() != metadata['library_sha256']:
    raise SystemExit('cuPo runtime metadata does not match libcupo.so; rebuild the runtime')
build = args.build_dir or args.plugin_root/'build'
plugin_metadata = json.loads((build/'plugin_build.json').read_text())
series = plugin_metadata.get('openmm_series')
if series not in ('8.4', '8.6'):
    raise SystemExit(f'Unsupported or missing OpenMM ABI {series!r}. Rebuild the plugin.')
metadata['openmm_series'] = series
metadata['openmm_max'] = {'8.4': '8.5', '8.6': '8.7'}[series]
if plugin_metadata['cuda_min'] != metadata['cuda_min']:
    raise SystemExit('Build the OpenMM plugin and cuPo runtime with the same CUDA major/minor')
package = args.plugin_root/'python/nv_openmm_plugin'
# The package holds the runtime once, under its SONAME (run_build).
shipped = sorted((package/'lib').glob('libcupo.so*'))
if len(shipped) != 1 or shipped[0].read_bytes() != library.read_bytes():
    raise SystemExit('The Python package contains a different cuPo runtime')
plugin_library = build/'cpp/platforms/cuda/libOpenMMNvidiaCUDA.so'
shipped_plugin = package/'lib/libOpenMMNvidiaCUDA.so'
if shipped_plugin.read_bytes() != plugin_library.read_bytes():
    raise SystemExit('The Python package contains a different CUDA plugin')
metadata['plugin_library_sha256'] = hashlib.sha256(plugin_library.read_bytes()).hexdigest()
(package/'runtime_build.json').write_text(json.dumps(metadata, indent=2)+'\n')
requirements = [f'{name}>={metadata[minimum]},<{metadata[maximum]}' for name, minimum, maximum in [
    ('nvidia-cuda-runtime', 'cuda_min', 'cuda_max'),
    ('nvidia-cufft', 'cufft_min', 'cufft_max'),
    ('nvidia-nvjitlink', 'cuda_min', 'cuda_max'),
    ('nvidia-cuda-nvrtc', 'cuda_min', 'cuda_max')]]
# Both pip and conda read the ABI series from the linked plugin's metadata.
# The CUDA extra is named so that pip moves
# OpenMM and its CUDA platform (OpenMM-CUDA-<major>, which the extra pins to the same
# version) together, never one without the other. A conda OpenMM inside the range
# satisfies this as it is: pip sees it through its egg-info, which declares no
# extras, so pip warns that the extra is missing and installs nothing over it.
cuda_major = metadata['cuda_min'].split('.')[0]
requirements.append(f"openmm[cuda{cuda_major}]>={series},<{metadata['openmm_max']}")
(args.plugin_root/'runtime-requirements.txt').write_text('\n'.join(requirements)+'\n')
