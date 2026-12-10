"""Coordinate conversion utilities for constructing flowlines."""

from typing import Optional, Sequence

from pyearthriver.classes.edge import pyedge
from pyearthriver.classes.flowline import pyflowline
from pyearthriver.classes.vertex import pyvertex


def convert_gcs_coordinates_to_flowline(
    aCoordinates_in: Sequence[Sequence[float]],
) -> Optional[pyflowline]:
    """Convert a sequence of (longitude, latitude) coordinates to a pyflowline object.

    Args:
        aCoordinates_in: Sequence of ``[lon, lat]`` coordinate pairs.

    Returns:
        Constructed ``pyflowline`` object, or ``None`` if fewer than one valid
        edge can be formed.
    """
    npoint = len(aCoordinates_in)
    if npoint < 2:
        return None

    aVertex = [
        pyvertex({"dLongitude_degree": x, "dLatitude_degree": y}) for x, y in aCoordinates_in
    ]
    aEdge = [
        pyedge(aVertex[j], aVertex[j + 1])
        for j in range(npoint - 1)
        if aVertex[j] != aVertex[j + 1]
    ]
    if not aEdge:
        return None

    return pyflowline(aEdge)
