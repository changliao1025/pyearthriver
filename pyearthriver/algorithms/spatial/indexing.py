"""
Unified spatial indexing and query dispatcher.

Re-exports spatial routines from auxiliary/, which handle Cython acceleration
and pure-Python fallback internally.
"""

from pyearthriver.algorithms.auxiliary.find_index_in_list import _HAS_CYTHON as _HAS_CYTHON_INDEX
from pyearthriver.algorithms.auxiliary.find_index_in_list import (
    add_unique_vertex,
    find_vertex_on_edge,
)
from pyearthriver.algorithms.auxiliary.find_vertex_in_list import _HAS_CYTHON as _HAS_CYTHON_VERTEX
from pyearthriver.algorithms.auxiliary.find_vertex_in_list import find_vertex_in_list

CYTHON_ACCELERATED = _HAS_CYTHON_INDEX and _HAS_CYTHON_VERTEX

__all__ = [
    "find_vertex_in_list",
    "find_vertex_on_edge",
    "add_unique_vertex",
    "CYTHON_ACCELERATED",
]
