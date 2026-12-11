# PyEarthRiver

<p align="center">
  <img src="https://raw.githubusercontent.com/changliao1025/pyearthriver/main/assets/logo.svg" alt="PyEarthRiver Logo" width="160">
</p>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25015990.svg)](https://doi.org/10.5281/zenodo.25015990)
[![License](https://img.shields.io/badge/license-BSD%203--Clause-blue.svg)](https://github.com/changliao1025/pyearthriver/blob/main/LICENSE)
[![PyPI version](https://badge.fury.io/py/pyearthriver.svg)](https://badge.fury.io/py/pyearthriver)
[![PyPI Downloads](https://static.pepy.tech/badge/pyearthriver)](https://pepy.tech/project/pyearthriver)

> A Python library for analyzing, conditioning, and processing river network flowlines using graph-based algorithms.

## Overview

PyEarthRiver handles complex river networks with braided channels, loops, and parallel streams using directed graph representations and topological conditioning pipelines.

**PyEarthSuite Ecosystem:**
PyEarthRiver is part of the modular **PyEarthSuite** ecosystem:

- **[pyearth](https://github.com/changliao1025/pyearth)** - Core GIS operations, spatial toolbox, and system utilities
- **[pyearthviz](https://github.com/changliao1025/pyearthviz)** - 2D visualization utilities
- **[pyearthviz3d](https://github.com/changliao1025/pyearthviz3d)** - 3D visualization with GeoVista
- **[pyearthriver](https://github.com/changliao1025/pyearthriver)** (this package) - River network graph algorithms and data structures
- **[pyearthmesh](https://github.com/changliao1025/pyearthmesh)** - Mesh generation and manipulation tools
- **[pyearthbuffer](https://github.com/changliao1025/pyearthbuffer)** - Spatial buffering utilities
- **[pyearthhelp](https://github.com/changliao1025/pyearthhelp)** - Helper utilities for data access (NWIS, NLDI, GSIM) and HPC operations

## Installation

### Conda / Pip (Recommended)

```bash
pip install pyearthriver
```

### Building from Source

Building from source with Cython extensions (`pyearthriver/algorithms/cython/kernel.pyx`) requires a C++ compiler, Cython, and NumPy (if the Cython extension is not built, PyEarthRiver automatically falls back to pure-Python implementations):

```bash
git clone https://github.com/changliao1025/pyearthriver.git
cd pyearthriver
python setup.py build_ext --inplace
pip install --no-build-isolation --no-deps -e .
```

For development and testing:

```bash
pip install -e ".[dev]"
pytest
```

## Quick Start

### 1. High-Level River Network Conditioning Pipeline

```python
from pyearthriver import (
    condition_river_network,
    read_flowlines_from_vector,
    export_flowline_to_vector,
)

# Load flowlines from vector (GeoJSON, Shapefile, GeoPackage, etc.)
flowlines = read_flowlines_from_vector("river_network.geojson")

# Execute end-to-end topological conditioning
graph, conditioned_flowlines = condition_river_network(
    flowlines,
    outlet_vertex=flowlines[-1].pVertex_end,
    remove_braids=True,
    remove_cycles=True,
    compute_stream_order=True,
)

# Export cleaned network for downstream hydrologic models (e.g. pyflowline, MOSART)
export_flowline_to_vector(conditioned_flowlines, "conditioned_network.geojson")
```

### 2. Fine-Grained Graph Analysis

```python
from pyearthriver import pyrivergraph, read_flowlines_from_vector

flowlines = read_flowlines_from_vector("river_network.geojson")
graph = pyrivergraph(flowlines)

# Detect and remove braided river channels
graph.remove_braided_river()

# Detect and break cycles/loops
graph.remove_cycle()

# Calculate Strahler stream orders
ordered_flowlines, orders = graph.define_stream_order(iFlag_so_method_in=1)
```

## Key Features

- **River Network Graph Analysis:** Build and analyze river networks as directed graphs
- **Braided Channel Detection:** Identify and process braided river channels
- **Cycle Detection:** Detect and handle loops in river networks
- **Confluence Analysis:** Analyze river confluence points and junctions
- **Flowline Processing & Topology:** Condition flowline data and compute Strahler stream orders
- **Runnable Examples:** Sample datasets and scripts are available in [`examples/`](https://github.com/changliao1025/pyearthriver/tree/main/examples) (`01_basic_network_construction.py` through `04_pyflowline_integration_pipeline.py`)

## Documentation

See the repository [`examples/`](https://github.com/changliao1025/pyearthriver/tree/main/examples) and source docstrings for detailed usage. Contributions are welcome via Pull Request.

## Citation

If you use `PyEarthRiver` in your research, please cite:

```bibtex
@software{pyearthriver,
  author = {Liao, Chang},
  title = {PyEarthRiver: River Network Graph Analysis Library},
  year = {2025},
  url = {https://github.com/changliao1025/pyearthriver}
}
```

## Acknowledgments

This work was supported by the U.S. Department of Energy's Earth and Environmental System Sciences Division.

A portion of this research was performed using `Earth System Numerical Simulation Facility` Research Computing at Institute of Atmospheric Physics, Chinese Academy of Sciences.

## License & Disclaimer

Copyright © 2025, Chang Liao.
Copyright © 2026, Institute of Atmospheric Physics, Chinese Academy of Sciences (IAP).
Licensed under the **BSD 3-Clause License** — see [LICENSE](https://github.com/changliao1025/pyearthriver/blob/main/LICENSE) for the full terms and conditions. See also [disclaimer.md](https://github.com/changliao1025/pyearthriver/blob/main/disclaimer.md).

**Disclaimer:**
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
