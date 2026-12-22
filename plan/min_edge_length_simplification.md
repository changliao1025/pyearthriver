# Design: Minimum Segment/Edge Length Enforcement in `pyearthriver`

## 1. Problem Statement
When `pyflowline` exports `flowline_simplified.geojson` for constrained mesh generation in `pyearthmesh` (`iFlag_geom_river_network: true`), JIGSAW inserts every vertex and edge (`pyedge`) of each `pyflowline` as a hard 1D constraint (`addline`).

In real river networks (e.g., Mississippi River Basin), simplified flowlines can still contain many short segments (`~0.3–0.6 km`), including short terminal segments entering river confluences. When JIGSAW's target river resolution (`river_network_km`, e.g. `3 km`) and minimum spacing floor (`hfun_hmin`, e.g. `2 km`) are larger than those constrained segments, JIGSAW is forced to bridge short constrained edges with larger triangles. Near confluences, this produces obtuse/sliver primal triangles whose Voronoi dual circumcenters collapse or cross—causing:
- zero-length dual edges,
- duplicate vertex indices, and
- self-intersecting MPAS dual polygons.

### 1.1 Illustration of the Issue (Short Edges Near a Confluence)

```mermaid
flowchart LR
    subgraph Before["Before: Short Constrained Edges Near Confluence C (< dDistance)"]
        direction LR
        u0["u0"] -->|"~2.5 km"| u1["u1"]
        u1 -->|"< 0.6 km (short)"| C(("Confluence C"))
        w0["w0"] -->|"~2.5 km"| w1["w1"]
        w1 -->|"< 0.6 km (short)"| C
        C -->|"< 0.6 km (short)"| d1["d1"]
        d1 -->|"~2.5 km"| d2["d2"]
    end
```

Because `u1 -> C`, `w1 -> C`, and `C -> d1` are hard constrained edges much shorter than JIGSAW's `3 km` target spacing, JIGSAW is forced to build obtuse/sliver triangles around `C`, causing their Voronoi circumcenters to collapse or cross.

## 2. Goal
Add a topology-preserving function in `pyearthriver` (and expose it on `pyrivergraph`) to ensure that the **last edge** (or optionally **all edges**) of each `pyflowline` meets a minimum length threshold `dDistance` (in meters), while strictly preserving graph endpoints (`pVertex_start` and `pVertex_end` at headwaters, confluences, and outlets).

## 3. Proposed API

### 3.1 Algorithm Function (`pyearthriver/algorithms/topology/segmentation.py`)
```python
def enforce_min_edge_length(
    graph_or_flowlines: Union["pyrivergraph", List[pyflowline]],
    dDistance: float,
    mode: str = "auto",
) -> List[pyflowline]:
```
- **Parameters**:
  - `graph_or_flowlines`: A `pyrivergraph` instance or a `List[pyflowline]` (matching `split_flowline_by_length`).
  - `dDistance`: Minimum edge length threshold in meters (`dDistance > 0`, raises `ValueError` otherwise).
  - `mode`:
    - `"auto"` (default): selects the mode per flowline based on true confluence connectivity (`in_degree + out_degree >= 3`):
      - **Confluence → Confluence** (interior): `"ends"`
      - **Headwater / non-confluence → Confluence**: `"last"`
      - **Confluence → Outlet / non-confluence**: `"first"`
      - **Neither end is a confluence** (isolated or degree-2 continuation joints): left unchanged
    - `"ends"`: Enforces `edge.dLength >= dDistance` on **both** the first edge and the last edge of each flowline.
    - `"last"`: Enforces `edge.dLength >= dDistance` on the **last** edge only.
    - `"first"`: Enforces `edge.dLength >= dDistance` on the **first** edge only.
    - `"all"`: Enforces `edge.dLength >= dDistance` across all edges of each flowline, including the first and last edges.
- **Returns**: `List[pyflowline]` with updated edges and copied attributes (`pNewFlowline.copy_attributes(pFlowline)`). If `graph_or_flowlines` is a `pyrivergraph` and any flowline changed, `graph_or_flowlines._update_graph_flowlines(aFlowline_out)` is called automatically.

### 3.2 `pyrivergraph` Method (`pyearthriver/classes/rivergraph.py`)
```python
def enforce_min_edge_length(
    self,
    dDistance: float,
    mode: str = "auto",
) -> List[pyflowline]:
```
Delegates to `pyearthriver.algorithms.topology.segmentation.enforce_min_edge_length(self, dDistance, mode=mode)`.

### 3.3 Exports (`pyearthriver/algorithms/topology/__init__.py`)
Export `enforce_min_edge_length` in `__all__`.

## 4. Algorithm Details

Given a `pyflowline` with edges `[e_0, e_1, ..., e_{n-1}]` and vertex chain `V = [v_0, v_1, ..., v_n]` where `v_0 = pFlowline.pVertex_start` and `v_n = pFlowline.pVertex_end`:

1. **Early return (short / single-edge flowlines)**:
   - If `len(pFlowline.aEdge) <= 1` or `pFlowline.dLength <= dDistance`, return `pFlowline` unchanged (topological endpoints `v_0` and `v_n` cannot be moved without altering graph connectivity).

2. **`mode == "first"` (walk forward from `v_0`)**:
   - Start from index `k = 1` and step forward (`k = 1, 2, ..., n`).
   - Construct candidate leading edge `e_head = pyedge(v_0, v_k)` and check `e_head.dLength >= dDistance`.
   - Stop at the smallest `k` satisfying `e_head.dLength >= dDistance`, or `k = n` if even `pyedge(v_0, v_n).dLength < dDistance`.
   - Replace prefix edges `[e_0, ..., e_{k-1}]` with `e_head` followed by suffix `[e_k, ..., e_{n-1}]`.

3. **`mode == "last"` (walk backward from `v_n`)**:
   - Start from index `k = n - 1` and step backward (`k = n - 1, n - 2, ..., 0`).
   - Construct candidate terminal edge `e_tail = pyedge(v_k, v_n)` and check `e_tail.dLength >= dDistance`.
   - Stop at the largest `k` satisfying `e_tail.dLength >= dDistance`, or `k = 0` if even `pyedge(v_0, v_n).dLength < dDistance`.
   - Keep prefix edges `[e_0, ..., e_{k-1}]` followed by `e_tail`, rebuild `pyflowline`, and call `copy_attributes(pFlowline)`.
   - Note: Using `pyedge(v_k, v_n).dLength` (straight-line geodesic distance) rather than summed polyline arc length guarantees that the actual constrained edge passed to JIGSAW has length `>= dDistance`.

4. **`mode == "ends"` (apply `"first"` then `"last"`)**:
   - Run the `"first"` pass to ensure the leading edge leaving `v_0` has `dLength >= dDistance`.
   - If more than 1 edge remains, run the `"last"` pass on the resulting vertex chain to ensure the trailing edge entering `v_n` also has `dLength >= dDistance`. (If the remaining suffix after `v_k` is shorter than `dDistance`, the backward pass naturally collapses to `[v_0, v_n]`.)
   - This protects **all** branches meeting at a confluence: both the incoming tributaries' last edges and the outgoing downstream reach's first edge.

5. **`mode == "all"` (forward pass + tail adjustment)**:
   - Maintain `kept = [v_0]`.
   - For `i = 1 .. n - 1`: if `pyedge(kept[-1], v_i).dLength >= dDistance`, append `v_i` to `kept`.
   - Ensure the final segment `(kept[-1], v_n)` also meets `dDistance`: while `len(kept) > 1` and `pyedge(kept[-1], v_n).dLength < dDistance`, pop `kept[-1]`.
   - Append `v_n`, build `pyedge(kept[m], kept[m+1])` for each consecutive pair, rebuild `pyflowline`, and call `copy_attributes(pFlowline)`.

6. **Topology & Attribute Preservation**:
   - `v_0` and `v_n` are never removed or moved, so all confluence, headwater, and outlet vertices in `pyrivergraph` remain identical.
   - Flowline attributes (`lFlowlineID`, `iStream_order`, `iStream_segment`, `dDrainage_area`, etc.) are preserved via `copy_attributes`.

### 4.1 Illustration of the Solution (`mode="ends"`)

```mermaid
flowchart LR
    subgraph After["After: enforce_min_edge_length(..., mode='ends')"]
        direction LR
        u0["u0 (kept)"] -->|">= dDistance"| C(("Confluence C (preserved)"))
        w0["w0 (kept)"] -->|">= dDistance"| C
        C -->|">= dDistance"| d2["d2 (kept)"]
    end
```

- **Upstream tributaries** drop `u1` and `w1` so their **last** edges (`u0 -> C`, `w0 -> C`) satisfy `>= dDistance`.
- **Downstream reach** drops `d1` so its **first** edge (`C -> d2`) satisfies `>= dDistance`.
- **Confluence `C`** and all interior vertices beyond `u0`, `w0`, and `d2` remain untouched.

### 4.2 Illustration of `mode="all"` (Full-Reach Simplification)

`mode="all"` runs a **forward greedy pass** followed by a **tail adjustment** so every constrained edge along the entire reach satisfies `>= dDistance`, while keeping `v_0` and `v_n` fixed:

```mermaid
flowchart LR
    subgraph BeforeAll["Before: Sub-cell staircase along full reach (e.g., dDistance = 5 km)"]
        direction LR
        a0["v0 (kept)"] -->|"0.6 km"| a1["v1 (drop)"]
        a1 -->|"0.6 km"| a2["v2 (drop)"]
        a2 -->|"4.0 km"| a3["v3 (kept: 5.1 km from v0)"]
        a3 -->|"0.6 km"| a4["v4 (drop)"]
        a4 -->|"4.8 km"| a5["v5 (kept -> popped in tail step)"]
        a5 -->|"0.7 km"| a6["v6 = vn (end)"]
    end
```

```mermaid
flowchart LR
    subgraph After All["After: enforce_min_edge_length(..., mode='all')"]
        direction LR
        b0["v0 (start preserved)"] -->|"5.1 km >= 5 km"| b3["v3 (kept)"]
        b3 -->|"5.9 km >= 5 km"| b6["v6 = vn (end preserved)"]
    end
```

**Step-by-step trace:**
1. **Forward pass (`kept = [v0]`):**
   - `v1` (0.6 km from `v0`) < 5 km → dropped.
   - `v2` (1.2 km from `v0`) < 5 km → dropped.
   - `v3` (5.1 km from `v0`) ≥ 5 km → **kept** (`kept = [v0, v3]`).
   - `v4` (0.6 km from `v3`) < 5 km → dropped.
   - `v5` (5.4 km from `v3`) ≥ 5 km → **kept** (`kept = [v0, v3, v5]`).
2. **Tail adjustment (check distance from `kept[-1]` to `vn = v6`):**
   - `v5 → v6` is `0.7 km` < 5 km → **pop `v5`** (`kept = [v0, v3]`).
   - `v3 → v6` is `5.9 km` ≥ 5 km → stop.
3. **Rebuild:** Append `v6` and emit edges `v0 → v3` (`5.1 km`) and `v3 → v6` (`5.9 km`). Both meet `>= dDistance`, and the topological endpoints `v0` and `v6` are unchanged.

> **Edge case:** If the end-to-end straight-line distance `pyedge(v0, vn).dLength < dDistance`, the tail adjustment pops back to `kept = [v0]` and emits the single straight edge `v0 → vn` (never moves `v0` or `vn`).

## 5. Integration in `pyflowline` (Follow-up)
In `pyflowline/algorithms/process_flowline.py` (called by `pyflowline/classes/basin.py`), after `merge_flowline()` / `define_stream_segment()` (and before exporting `flowline_simplified.geojson`), optionally call:
```python
pRivergraph.enforce_min_edge_length(dThreshold_min_edge_length, mode="auto")
```
when a minimum edge length threshold is enabled.

## 6. Verification Plan
Add unit tests in `pyearthriver/tests/` covering:
1. `mode="auto"`: Selects `"last"` for headwater → confluence, `"first"` for confluence → outlet, `"ends"` for confluence → confluence, and leaves non-confluence reaches unchanged (using `in_degree + out_degree >= 3`).
2. `mode="first"`, `mode="last"`, and `mode="ends"`: Flowline with short leading and/or trailing edges collapses the head/tail so `aEdge[0].dLength >= dDistance` and/or `aEdge[-1].dLength >= dDistance` while keeping interior edges and both endpoints unchanged.
3. `mode="all"`: Flowline with many short edges collapses interior and trailing edges so every edge has `dLength >= dDistance` (when end-to-end distance `>= dDistance`).
4. Edge cases: single-edge flowline, total flowline shorter than `dDistance` (collapses to `[v_0, v_n]` in `"last"`/`"all"` when `n > 1`, or unchanged when `n == 1`), invalid `dDistance <= 0` or invalid `mode` raising `ValueError`.
5. `pyrivergraph.enforce_min_edge_length(...)` updates `graph.aFlowline` and preserves confluences and outlet connectivity.
