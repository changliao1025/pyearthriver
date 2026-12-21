"""
Topology segmentation and merging algorithms for river networks.
"""

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from pyearthriver.algorithms.spatial import find_vertex_on_edge
from pyearthriver.classes.edge import pyedge
from pyearthriver.classes.flowline import pyflowline

if TYPE_CHECKING:
    from pyearthriver.classes.rivergraph import pyrivergraph
    from pyearthriver.classes.vertex import pyvertex

logger = logging.getLogger(__name__)


def build_bidirectional_segment(
    graph: "pyrivergraph",
    start_flowline_idx: int,
    start_vertex_id: int,
    end_vertex_id: int,
    merge_vertices: Set[int],
    processed_flowlines: Set[int],
) -> List[int]:
    """
    Build a complete linear segment by extending both upstream and downstream
    from the starting flowline.

    Args:
        graph (pyrivergraph): The river graph instance.
        start_flowline_idx (int): Index of the flowline to start building from.
        start_vertex_id (int): Start vertex ID of the starting flowline.
        end_vertex_id (int): End vertex ID of the starting flowline.
        merge_vertices (Set[int]): Set of degree-2 vertices that can be merged.
        processed_flowlines (Set[int]): Set of already processed flowline indices.

    Returns:
        List[int]: List of flowline indices in upstream-to-downstream order.
    """
    upstream_segment: List[int] = []
    downstream_segment = [start_flowline_idx]

    # Extend upstream from start vertex
    current_start = start_vertex_id
    while current_start in merge_vertices:
        upstream_flowlines = []
        for fl_idx, (fl_start, fl_end) in graph.aFlowline_edges.items():
            if fl_end == current_start and fl_idx not in processed_flowlines:
                upstream_flowlines.append(fl_idx)

        if len(upstream_flowlines) == 1:
            upstream_flowline_idx = upstream_flowlines[0]
            upstream_segment.insert(0, upstream_flowline_idx)
            current_start, _ = graph.aFlowline_edges[upstream_flowline_idx]
        else:
            break

    # Extend downstream from end vertex
    current_end = end_vertex_id
    while current_end in merge_vertices:
        downstream_flowlines = [fl_idx for neighbor_id, fl_idx in graph.adjacency_list[current_end]]

        if len(downstream_flowlines) == 1:
            downstream_flowline_idx = downstream_flowlines[0]
            if downstream_flowline_idx not in processed_flowlines:
                downstream_segment.append(downstream_flowline_idx)
                if downstream_flowline_idx in graph.aFlowline_edges:
                    _, current_end = graph.aFlowline_edges[downstream_flowline_idx]
                else:
                    break
            else:
                break
        else:
            break

    complete_segment = upstream_segment + downstream_segment
    return complete_segment


def find_linear_segments(graph: "pyrivergraph") -> List[List[int]]:
    """
    Find linear segments that can be merged into single flowlines.

    A linear segment is a chain of flowlines where each intermediate vertex
    has exactly one incoming and one outgoing edge (degree 2 vertices).

    Args:
        graph (pyrivergraph): The river graph instance.

    Returns:
        List[List[int]]: List of linear segments (flowline indices ordered upstream to downstream).
    """
    linear_segments = []
    processed_flowlines: Set[int] = set()

    merge_vertices = set()
    for vertex_id in graph.id_to_vertex.keys():
        if graph.in_degree[vertex_id] == 1 and graph.out_degree[vertex_id] == 1:
            merge_vertices.add(vertex_id)

    logger.debug(f"Found {len(merge_vertices)} degree-2 vertices for potential merging")

    for flowline_idx, (start_id, end_id) in graph.aFlowline_edges.items():
        if flowline_idx in processed_flowlines:
            continue

        segment = build_bidirectional_segment(
            graph,
            flowline_idx,
            start_id,
            end_id,
            merge_vertices,
            processed_flowlines,
        )

        if len(segment) > 1:
            linear_segments.append(segment)
            processed_flowlines.update(segment)
            logger.debug(f"Found linear segment with {len(segment)} flowlines: {segment}")

    logger.info(f"Found {len(linear_segments)} linear segments for potential merging")
    return linear_segments


def merge_flowline_segment(
    segment_flowlines: List[pyflowline],
) -> Optional[pyflowline]:
    """
    Merge a chain of flowlines into a single flowline.

    Args:
        segment_flowlines (List[pyflowline]): List of flowlines to merge.

    Returns:
        Optional[pyflowline]: Merged flowline or None if merge failed.
    """
    if not segment_flowlines:
        return None

    try:
        merged_flowline = segment_flowlines[-1]
        for flowline in segment_flowlines[-2::-1]:
            flowline_up = flowline
            merged_flowline = merged_flowline.merge_upstream(flowline_up)

        return merged_flowline
    except Exception as e:
        logger.error(f"Error merging flowline segment: {e}")
        return None


def merge_flowline(graph: "pyrivergraph") -> List[pyflowline]:
    """
    Merge linear segments of flowlines into single flowlines.

    Identifies chains of flowlines where intermediate vertices have degree 2
    and creates new merged flowlines to replace them.

    Args:
        graph (pyrivergraph): The river graph instance.

    Returns:
        List[pyflowline]: List of flowlines with linear segments merged.
    """
    flowlines = graph.aFlowline

    try:
        linear_segments = find_linear_segments(graph)

        if not linear_segments:
            logger.info("No linear segments found for merging")
            return graph.aFlowline

        logger.info(f"Found {len(linear_segments)} linear segments to merge")

        merged_flowlines = []
        processed_indices = set()

        for segment in linear_segments:
            if len(segment) < 2:
                continue

            try:
                segment_flowlines = [flowlines[idx] for idx in segment if idx < len(flowlines)]

                if len(segment_flowlines) < 2:
                    continue

                merged_flowline = merge_flowline_segment(segment_flowlines)
                if merged_flowline is not None:
                    merged_flowlines.append(merged_flowline)
                    processed_indices.update(segment)
                    logger.debug(f"Merged {len(segment_flowlines)} flowlines into single flowline")

            except Exception as e:
                logger.error(f"Error merging segment {segment}: {e}")
                continue

        for i, flowline in enumerate(flowlines):
            if i not in processed_indices:
                merged_flowlines.append(flowline)

        logger.info(
            f"Merged {len(linear_segments)} segments, "
            f"resulting in {len(merged_flowlines)} flowlines "
            f"(reduced from {len(flowlines)})"
        )

        graph._update_graph_flowlines(merged_flowlines)
        return merged_flowlines

    except Exception as e:
        logger.error(f"Error in merge_flowline: {e}")
        return graph.aFlowline


def split_flowline(
    graph: "pyrivergraph",
    aVertex_in: Optional[List["pyvertex"]] = None,
    iFlag_intersect: Optional[int] = None,
    iFlag_use_id: Optional[int] = None,
) -> List[pyflowline]:
    """
    Split flowlines based on intersection with a list of vertices.

    Args:
        graph (pyrivergraph): The river graph instance.
        aVertex_in (Optional[List[pyvertex]]): List of vertices to split on. Defaults to graph.aVertex.
        iFlag_intersect (Optional[int]): 1 if vertices may lie along edges without being edge endpoints.
        iFlag_use_id (Optional[int]): 1 if matching using flowline IDs.

    Returns:
        List[pyflowline]: Split flowlines.
    """
    iFlag_graph_update = 0
    aFlowline_in = graph.aFlowline
    aFlowline_out = list()
    nFlowline = len(aFlowline_in)

    if aVertex_in is None:
        aVertex_in = graph.aVertex

    aVertex_in_set = set(aVertex_in)

    for i in range(nFlowline):
        pFlowline = aFlowline_in[i]
        iStream_order = pFlowline.iStream_order
        iFlag_dam = pFlowline.iFlag_dam
        nEdge = pFlowline.nEdge
        iPart = 0
        aVertex = list()
        aVertex_all = list()

        for j in range(nEdge):
            pEdge = pFlowline.aEdge[j]
            pVertex = pEdge.pVertex_start
            aVertex_all.append(pVertex)

            if aVertex_in and pVertex in aVertex_in_set:
                iPart += 1
                aVertex.append(pVertex)

            if iFlag_intersect is not None:
                if iFlag_use_id is not None:
                    aDistance = list()
                    iFlag_exist = 0
                    aVertex_dummy = list()
                    aIndex = list()
                    npoint = 0
                    for k in range(len(aVertex_in)) if aVertex_in else []:
                        pVertex0 = aVertex_in[k]
                        if pVertex0.lFlowlineID == pFlowline.lFlowlineID:
                            iFlag_exist = 1
                            distance = pEdge.pVertex_start.calculate_distance(pVertex0)
                            if distance == 0:
                                continue
                            iPart = iPart + 1
                            aDistance.append(distance)
                            aVertex_dummy.append(pVertex0)
                            aIndex.append(k)
                            npoint = npoint + 1

                    if aDistance:
                        aIndex_order = np.argsort(aDistance)
                        for k in aIndex_order:
                            pVertex_dummy = aVertex_in[aIndex[k]]
                            aVertex.append(pVertex_dummy)
                            aVertex_all.append(pVertex_dummy)
                else:
                    iFlag_exist, npoint, aIndex = (
                        find_vertex_on_edge(aVertex_in, pEdge) if aVertex_in else (0, 0, [])
                    )
                    if iFlag_exist == 1:
                        for m in range(npoint):
                            pVertex_dummy = aVertex_in[aIndex[m]]
                            iPart = iPart + 1
                            aVertex.append(pVertex_dummy)
                            aVertex_all.append(pVertex_dummy)

        pVertex = pFlowline.pVertex_end
        aVertex_all.append(pVertex)

        if aVertex_in and pVertex in aVertex_in_set:
            iPart = iPart + 1
            aVertex.append(pVertex)

        if iPart == 0:
            logger.warning("No matching vertices found during split")
        else:
            if iPart >= 2:
                nLine = iPart - 1
                aVertex_index = [
                    aVertex_all.index(pVertex) for pVertex in aVertex if pVertex in aVertex_all
                ]

                for k in range(nLine):
                    t = aVertex_index[k]
                    s = aVertex_index[k + 1]
                    if s != t:
                        aEdge = [
                            pyedge.create(aVertex_all[l], aVertex_all[l + 1]) for l in range(t, s)
                        ]
                        aEdge = [edge for edge in aEdge if edge is not None]
                        pFlowline1 = pyflowline(aEdge)
                        pFlowline1.iStream_order = iStream_order
                        pFlowline1.iFlag_dam = iFlag_dam
                        aFlowline_out.append(pFlowline1)
                        nEdge_new = pFlowline1.nEdge
                        if nEdge_new != nEdge:
                            iFlag_graph_update = 1

    if iFlag_graph_update == 1:
        graph._update_graph_flowlines(aFlowline_out)
    return aFlowline_out


def split_edge_by_length(pEdge_in: pyedge, dLength_in: float) -> List[pyedge]:
    """
    Split a pyedge into segments of maximum length dLength_in.

    Delegates to pyedge.split_by_length from pyearthriver (which utilizes
    optimal spherical slerp interpolation) and ensures the subdivided endpoints
    are pyvertex instances with attributes preserved.

    Args:
        pEdge_in (pyedge): The input edge to split.
        dLength_in (float): The maximum allowed segment length in meters.

    Returns:
        List[pyedge]: List of split edge segments.
    """
    if dLength_in <= 0:
        raise ValueError("Length threshold must be positive.")

    if pEdge_in.dLength <= dLength_in:
        return [pEdge_in]

    from pyearthriver.classes.vertex import pyvertex

    aEdge_raw = pEdge_in.split_by_length(dLength_in)
    aEdge_out: List[pyedge] = []
    for edge in aEdge_raw:
        v_start = (
            edge.pVertex_start
            if isinstance(edge.pVertex_start, pyvertex)
            else pyvertex(edge.pVertex_start.__dict__)
        )
        v_end = (
            edge.pVertex_end
            if isinstance(edge.pVertex_end, pyvertex)
            else pyvertex(edge.pVertex_end.__dict__)
        )
        sub_edge = pyedge(v_start, v_end)
        sub_edge.lEdgeID = pEdge_in.lEdgeID
        sub_edge.lEdgeIndex = pEdge_in.lEdgeIndex
        sub_edge.lIndex_upstream = pEdge_in.lIndex_upstream
        sub_edge.lIndex_downstream = pEdge_in.lIndex_downstream
        aEdge_out.append(sub_edge)

    return aEdge_out


def split_flowline_by_length(
    graph_or_flowlines: Union["pyrivergraph", List[pyflowline]],
    dDistance: float,
) -> List[pyflowline]:
    """
    Split flowlines into segments whose total length does not exceed dDistance.

    Can be called with either a pyrivergraph instance or a list of pyflowline objects.
    When called with a pyrivergraph instance, the graph's internal flowlines and
    topological indices are automatically updated.

    Args:
        graph_or_flowlines: River graph instance or list of flowlines.
        dDistance (float): Maximum length of each resulting flowline segment in meters.

    Returns:
        List[pyflowline]: Split flowlines.
    """
    if dDistance <= 0:
        raise ValueError("Distance threshold must be positive.")

    if isinstance(graph_or_flowlines, list):
        aFlowline_in: List[pyflowline] = graph_or_flowlines
        is_graph = False
    else:
        aFlowline_in = graph_or_flowlines.aFlowline
        is_graph = True

    aFlowline_out: List[pyflowline] = []
    iFlag_graph_update = 0

    for pFlowline in aFlowline_in:
        if pFlowline.dLength <= dDistance:
            aFlowline_out.append(pFlowline)
            continue

        aEdge_subdivided: List[pyedge] = []
        for pEdge in pFlowline.aEdge:
            aEdge_subdivided.extend(split_edge_by_length(pEdge, dDistance))

        current_edges: List[pyedge] = []
        current_length: float = 0.0

        for edge in aEdge_subdivided:
            if current_edges and (current_length + edge.dLength > dDistance):
                pNewFlowline = pyflowline(current_edges)
                pNewFlowline.copy_attributes(pFlowline)
                aFlowline_out.append(pNewFlowline)
                current_edges = [edge]
                current_length = edge.dLength
            else:
                current_edges.append(edge)
                current_length += edge.dLength

        if current_edges:
            pNewFlowline = pyflowline(current_edges)
            pNewFlowline.copy_attributes(pFlowline)
            aFlowline_out.append(pNewFlowline)

        iFlag_graph_update = 1

    if is_graph and iFlag_graph_update == 1:
        assert not isinstance(graph_or_flowlines, list)
        graph_or_flowlines._update_graph_flowlines(aFlowline_out)

    return aFlowline_out


def split_flowline_to_edge(
    graph_or_flowlines: Union["pyrivergraph", List[pyflowline]],
) -> Tuple[List[pyflowline], List[pyedge]]:
    """
    Split flowlines into single-edge flowlines and extract all edges.

    Preserves parent flowline attributes on each single-edge flowline.
    If called with a pyrivergraph instance, updates the graph's internal state.

    Args:
        graph_or_flowlines: River graph instance or list of flowlines.

    Returns:
        Tuple[List[pyflowline], List[pyedge]]:
            - List of 1-edge pyflowline instances with inherited attributes
            - Flat list of pyedge instances
    """
    if isinstance(graph_or_flowlines, list):
        aFlowline_in: List[pyflowline] = graph_or_flowlines
        is_graph = False
    else:
        aFlowline_in = graph_or_flowlines.aFlowline
        is_graph = True

    aFlowline_out: List[pyflowline] = []
    aEdge_out: List[pyedge] = []

    for pFlowline in aFlowline_in:
        for pEdge in pFlowline.aEdge:
            aEdge_out.append(pEdge)
            pNewFlowline = pyflowline([pEdge])
            pNewFlowline.copy_attributes(pFlowline)
            aFlowline_out.append(pNewFlowline)

    if is_graph:
        assert not isinstance(graph_or_flowlines, list)
        graph_or_flowlines._update_graph_flowlines(aFlowline_out)

    return aFlowline_out, aEdge_out


_VALID_MIN_EDGE_MODES = ("auto", "first", "last", "ends", "all")


def _collapse_first_edges(edges: List[pyedge], dDistance: float) -> List[pyedge]:
    """Collapse leading short edges from the start vertex until dLength >= dDistance."""
    vertices = [edges[0].pVertex_start] + [e.pVertex_end for e in edges]
    n_last = len(vertices) - 1
    for k in range(1, n_last + 1):
        if vertices[0] == vertices[k]:
            continue
        head = pyedge(vertices[0], vertices[k])
        if head.dLength >= dDistance or k == n_last:
            return [head] + edges[k:]
    return list(edges)


def _collapse_last_edges(edges: List[pyedge], dDistance: float) -> List[pyedge]:
    """Collapse trailing short edges into the end vertex until dLength >= dDistance."""
    vertices = [edges[0].pVertex_start] + [e.pVertex_end for e in edges]
    for k in range(len(vertices) - 2, -1, -1):
        if vertices[k] == vertices[-1]:
            continue
        tail = pyedge(vertices[k], vertices[-1])
        if tail.dLength >= dDistance or k == 0:
            return edges[:k] + [tail]
    return list(edges)


def enforce_min_edge_length(
    graph_or_flowlines: Union["pyrivergraph", List[pyflowline]],
    dDistance: float,
    mode: str = "auto",
) -> List[pyflowline]:
    """
    Enforce a minimum straight-line edge length on flowlines while preserving endpoints.

    Drops intermediate vertices near flowline ends (or along the full reach) so that
    resulting ``pyedge`` segments meet ``dDistance`` without moving topological start/end
    vertices (headwaters, confluences, or outlets).

    Args:
        graph_or_flowlines: River graph instance or list of flowlines.
        dDistance (float): Minimum edge length threshold in meters (must be > 0).
        mode (str): Which edges to enforce:
            - ``"auto"`` (default): choose per flowline based on connectivity—
              headwater (``in_degree(start) == 0``) uses ``"last"``, outlet
              (``out_degree(end) == 0``) uses ``"first"``, interior reaches use
              ``"ends"``, and isolated reaches are left unchanged.
            - ``"ends"``: enforce on both the first and last edge.
            - ``"first"``: enforce on the first edge only.
            - ``"last"``: enforce on the last edge only.
            - ``"all"``: enforce across all edges including the last edge.

    Returns:
        List[pyflowline]: Updated flowlines with copied attributes.
    """
    if dDistance <= 0:
        raise ValueError("Distance threshold must be positive.")
    if mode not in _VALID_MIN_EDGE_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {_VALID_MIN_EDGE_MODES}.")

    if isinstance(graph_or_flowlines, list):
        aFlowline_in: List[pyflowline] = graph_or_flowlines
        is_graph = False
    else:
        aFlowline_in = graph_or_flowlines.aFlowline
        is_graph = True

    degree_map: Optional[Dict["pyvertex", int]] = None
    if mode == "auto" and not is_graph:
        degree_map = {}
        for fl in aFlowline_in:
            degree_map[fl.pVertex_start] = degree_map.get(fl.pVertex_start, 0) + 1
            degree_map[fl.pVertex_end] = degree_map.get(fl.pVertex_end, 0) + 1

    aFlowline_out: List[pyflowline] = []
    iFlag_graph_update = 0

    for idx, pFlowline in enumerate(aFlowline_in):
        edges = list(pFlowline.aEdge)
        if len(edges) <= 1 or pFlowline.dLength <= dDistance:
            aFlowline_out.append(pFlowline)
            continue

        if mode == "auto":
            if is_graph:
                assert not isinstance(graph_or_flowlines, list)
                edge_ids = graph_or_flowlines.aFlowline_edges.get(idx)
                start_id: Optional[int]
                end_id: Optional[int]
                if edge_ids is not None:
                    start_id, end_id = edge_ids
                else:
                    start_id = graph_or_flowlines.get_vertex_id(pFlowline.pVertex_start)
                    end_id = graph_or_flowlines.get_vertex_id(pFlowline.pVertex_end)
                start_is_conf = (
                    start_id is not None
                    and (
                        graph_or_flowlines.in_degree[start_id]
                        + graph_or_flowlines.out_degree[start_id]
                    )
                    >= 3
                )
                end_is_conf = (
                    end_id is not None
                    and (
                        graph_or_flowlines.in_degree[end_id] + graph_or_flowlines.out_degree[end_id]
                    )
                    >= 3
                )
            else:
                assert degree_map is not None
                start_is_conf = degree_map.get(pFlowline.pVertex_start, 0) >= 3
                end_is_conf = degree_map.get(pFlowline.pVertex_end, 0) >= 3

            if start_is_conf and end_is_conf:
                effective_mode = "ends"
            elif end_is_conf:
                effective_mode = "last"
            elif start_is_conf:
                effective_mode = "first"
            else:
                aFlowline_out.append(pFlowline)
                continue
        else:
            effective_mode = mode

        if effective_mode == "first":
            new_edges = _collapse_first_edges(edges, dDistance)
        elif effective_mode == "last":
            new_edges = _collapse_last_edges(edges, dDistance)
        elif effective_mode == "ends":
            new_edges = _collapse_first_edges(edges, dDistance)
            if len(new_edges) > 1:
                new_edges = _collapse_last_edges(new_edges, dDistance)
        else:  # effective_mode == "all"
            vertices = [edges[0].pVertex_start] + [e.pVertex_end for e in edges]
            kept = [vertices[0]]
            for v in vertices[1:-1]:
                if v == kept[-1]:
                    continue
                if pyedge(kept[-1], v).dLength >= dDistance:
                    kept.append(v)
            end_v = vertices[-1]
            while len(kept) > 1 and (
                kept[-1] == end_v or pyedge(kept[-1], end_v).dLength < dDistance
            ):
                kept.pop()
            if kept[-1] == end_v:
                new_edges = edges
            else:
                kept.append(end_v)
                new_edges = [pyedge(kept[i], kept[i + 1]) for i in range(len(kept) - 1)]

        if len(new_edges) != len(edges):
            pNewFlowline = pyflowline(new_edges)
            pNewFlowline.copy_attributes(pFlowline)
            aFlowline_out.append(pNewFlowline)
            iFlag_graph_update = 1
        else:
            aFlowline_out.append(pFlowline)

    if is_graph and iFlag_graph_update == 1:
        assert not isinstance(graph_or_flowlines, list)
        graph_or_flowlines._update_graph_flowlines(aFlowline_out)

    return aFlowline_out
