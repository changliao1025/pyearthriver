"""
Unit tests for pyrivergraph class:
- Initialization with flowlines and outlet
- Basic graph operations (vertex count, flowline count)
- Sources, sinks, and vertex lookups
- Network topology queries
"""

import unittest

from pyearthriver.classes.edge import pyedge
from pyearthriver.classes.flowline import pyflowline
from pyearthriver.classes.rivergraph import pyrivergraph
from pyearthriver.classes.vertex import pyvertex
from tests import conftest  # Ensures environment setup before imports


class TestPyRivergraph(unittest.TestCase):
    """Test suite for pyrivergraph initialization and operations."""

    def setUp(self):
        # Create a simple linear network: v1 -> v2 -> v3
        self.v1 = pyvertex({"dLongitude_degree": -77.0, "dLatitude_degree": 38.0, "lVertexID": 1})
        self.v2 = pyvertex({"dLongitude_degree": -77.1, "dLatitude_degree": 38.1, "lVertexID": 2})
        self.v3 = pyvertex({"dLongitude_degree": -77.2, "dLatitude_degree": 38.2, "lVertexID": 3})

        self.e1 = pyedge(self.v1, self.v2)
        self.e2 = pyedge(self.v2, self.v3)

        self.fl1 = pyflowline([self.e1])
        self.fl1.set_flowline_id(1)
        self.fl2 = pyflowline([self.e2])
        self.fl2.set_flowline_id(2)

        self.linear_flowlines = [self.fl1, self.fl2]

    def test_initialize_with_flowlines_and_outlet(self):
        """Test initializing pyrivergraph with flowlines and an outlet vertex."""
        graph = pyrivergraph(self.linear_flowlines, pVertex_outlet=self.v3)
        self.assertIsNotNone(graph)
        self.assertEqual(graph.pVertex_outlet, self.v3)
        self.assertEqual(len(graph.aFlowline), 2)
        self.assertEqual(graph.get_vertex_count(), 3)

    def test_initialize_without_outlet(self):
        """Test initializing pyrivergraph without specifying an outlet vertex."""
        graph = pyrivergraph(self.linear_flowlines)
        self.assertIsNotNone(graph)
        self.assertEqual(len(graph.aFlowline), 2)
        self.assertEqual(graph.get_vertex_count(), 3)

    def test_vertex_lookups(self):
        """Test vertex lookups by ID and reverse lookup."""
        graph = pyrivergraph(self.linear_flowlines)
        vertices = graph.get_vertices()
        self.assertEqual(len(vertices), 3)

        # Lookup internal ID for a vertex
        id_v1 = graph.get_vertex_id(self.v1)
        self.assertIsNotNone(id_v1)
        self.assertEqual(graph.get_vertex_by_id(id_v1), self.v1)

        id_v2 = graph.get_vertex_id(self.v2)
        self.assertIsNotNone(id_v2)
        self.assertEqual(graph.get_vertex_by_id(id_v2), self.v2)

        # Nonexistent vertex lookup
        v_missing = pyvertex({"dLongitude_degree": -80.0, "dLatitude_degree": 35.0})
        self.assertIsNone(graph.get_vertex_id(v_missing))
        self.assertIsNone(graph.get_vertex_by_id(9999))

    def test_sources_and_sinks(self):
        """Test identifying headwaters (sources) and river mouth (sinks)."""
        graph = pyrivergraph(self.linear_flowlines)
        sources = graph.get_sources()
        sinks = graph.get_sinks()

        # In linear network v1 -> v2 -> v3, v1 is source and v3 is sink
        id_v1 = graph.get_vertex_id(self.v1)
        id_v3 = graph.get_vertex_id(self.v3)

        self.assertEqual(sources, [id_v1])
        self.assertEqual(sinks, [id_v3])

    def test_branching_confluence_network(self):
        """Test a Y-shaped network with two tributaries joining at a confluence."""
        # Trib 1: v_a -> v_conf
        # Trib 2: v_b -> v_conf
        # Main:   v_conf -> v_mouth
        v_a = pyvertex({"dLongitude_degree": -77.0, "dLatitude_degree": 38.2, "lVertexID": 10})
        v_b = pyvertex({"dLongitude_degree": -77.0, "dLatitude_degree": 38.0, "lVertexID": 20})
        v_conf = pyvertex({"dLongitude_degree": -77.1, "dLatitude_degree": 38.1, "lVertexID": 30})
        v_mouth = pyvertex({"dLongitude_degree": -77.3, "dLatitude_degree": 38.1, "lVertexID": 40})

        fl_trib1 = pyflowline([pyedge(v_a, v_conf)])
        fl_trib1.set_flowline_id(101)
        fl_trib2 = pyflowline([pyedge(v_b, v_conf)])
        fl_trib2.set_flowline_id(102)
        fl_main = pyflowline([pyedge(v_conf, v_mouth)])
        fl_main.set_flowline_id(103)

        network = [fl_trib1, fl_trib2, fl_main]
        graph = pyrivergraph(network, pVertex_outlet=v_mouth)

        self.assertEqual(len(graph.aFlowline), 3)
        self.assertEqual(graph.get_vertex_count(), 4)

        sources = graph.get_sources()
        self.assertEqual(len(sources), 2)
        id_va = graph.get_vertex_id(v_a)
        id_vb = graph.get_vertex_id(v_b)
        self.assertIn(id_va, sources)
        self.assertIn(id_vb, sources)

        sinks = graph.get_sinks()
        id_mouth = graph.get_vertex_id(v_mouth)
        self.assertEqual(sinks, [id_mouth])

        outlets = graph.find_outlet_vertices()
        self.assertEqual(len(outlets), 1)
        self.assertEqual(outlets[0], v_mouth)

    def _make_short_ended_flowline(self):
        # Straight east-west line along lat=40:
        # 0.000 -> 0.005 (~0.43 km) -> 0.030 (~2.1 km) -> 0.060 (~2.6 km) -> 0.065 (~0.43 km)
        lons = [-100.000, -100.005, -100.030, -100.060, -100.065]
        verts = [
            pyvertex({"dLongitude_degree": lon, "dLatitude_degree": 40.0, "lVertexID": i + 1})
            for i, lon in enumerate(lons)
        ]
        edges = [pyedge(verts[i], verts[i + 1]) for i in range(len(verts) - 1)]
        fl = pyflowline(edges)
        fl.set_flowline_id(42)
        return fl, verts

    def test_enforce_min_edge_length_modes(self):
        """Test first, last, ends, and all modes of enforce_min_edge_length."""
        threshold = 1500.0  # meters

        # mode="last"
        fl, verts = self._make_short_ended_flowline()
        graph = pyrivergraph([fl], pVertex_outlet=verts[-1])
        out = graph.enforce_min_edge_length(threshold, mode="last")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].pVertex_start, verts[0])
        self.assertEqual(out[0].pVertex_end, verts[-1])
        self.assertEqual(out[0].lFlowlineID, 42)
        self.assertGreaterEqual(out[0].aEdge[-1].dLength, threshold)
        # First short edge untouched in mode="last"
        self.assertLess(out[0].aEdge[0].dLength, threshold)
        self.assertEqual(len(out[0].aEdge), 3)

        # mode="first"
        fl, verts = self._make_short_ended_flowline()
        graph = pyrivergraph([fl], pVertex_outlet=verts[-1])
        out = graph.enforce_min_edge_length(threshold, mode="first")
        self.assertGreaterEqual(out[0].aEdge[0].dLength, threshold)
        self.assertLess(out[0].aEdge[-1].dLength, threshold)
        self.assertEqual(len(out[0].aEdge), 3)

        # mode="ends"
        fl, verts = self._make_short_ended_flowline()
        graph = pyrivergraph([fl], pVertex_outlet=verts[-1])
        out = graph.enforce_min_edge_length(threshold, mode="ends")
        self.assertGreaterEqual(out[0].aEdge[0].dLength, threshold)
        self.assertGreaterEqual(out[0].aEdge[-1].dLength, threshold)
        self.assertEqual(out[0].pVertex_start, verts[0])
        self.assertEqual(out[0].pVertex_end, verts[-1])
        self.assertEqual(len(out[0].aEdge), 2)

        # mode="all"
        fl, verts = self._make_short_ended_flowline()
        graph = pyrivergraph([fl], pVertex_outlet=verts[-1])
        out = graph.enforce_min_edge_length(threshold, mode="all")
        self.assertTrue(all(e.dLength >= threshold for e in out[0].aEdge))
        self.assertEqual(out[0].pVertex_start, verts[0])
        self.assertEqual(out[0].pVertex_end, verts[-1])

    def test_enforce_min_edge_length_auto_mode(self):
        """Test mode='auto' picks last for headwater, first for outlet, ends for interior."""
        threshold = 1500.0  # meters

        # Headwater reaches (short at both ends): only last should collapse
        t1_verts = [
            pyvertex(
                {"dLongitude_degree": lon, "dLatitude_degree": 40.0 + lat_off, "lVertexID": 10 + i}
            )
            for i, (lon, lat_off) in enumerate(
                [
                    (-100.000, 0.05),
                    (-100.005, 0.05),
                    (-100.030, 0.03),
                    (-100.060, 0.005),
                    (-100.065, 0.0),
                ]
            )
        ]
        c1 = t1_verts[-1]
        t2_verts = [
            pyvertex(
                {"dLongitude_degree": lon, "dLatitude_degree": 40.0 - lat_off, "lVertexID": 20 + i}
            )
            for i, (lon, lat_off) in enumerate(
                [(-100.000, 0.05), (-100.005, 0.05), (-100.030, 0.03), (-100.060, 0.005)]
            )
        ] + [c1]
        # Interior reach (c1 -> c2): both ends should collapse
        mid_verts = [c1] + [
            pyvertex({"dLongitude_degree": lon, "dLatitude_degree": 40.0, "lVertexID": 30 + i})
            for i, lon in enumerate([-100.070, -100.095, -100.125, -100.130])
        ]
        c2 = mid_verts[-1]
        # Side tributary joining c2
        t3_verts = [
            pyvertex({"dLongitude_degree": -100.130, "dLatitude_degree": 40.05, "lVertexID": 40}),
            c2,
        ]
        # Outlet reach (c2 -> mouth, short at both ends): only first should collapse
        out_verts = [c2] + [
            pyvertex({"dLongitude_degree": lon, "dLatitude_degree": 40.0, "lVertexID": 50 + i})
            for i, lon in enumerate([-100.135, -100.160, -100.190, -100.195])
        ]

        fl_t1 = pyflowline([pyedge(t1_verts[i], t1_verts[i + 1]) for i in range(len(t1_verts) - 1)])
        fl_t1.set_flowline_id(1)
        fl_t2 = pyflowline([pyedge(t2_verts[i], t2_verts[i + 1]) for i in range(len(t2_verts) - 1)])
        fl_t2.set_flowline_id(2)
        fl_mid = pyflowline(
            [pyedge(mid_verts[i], mid_verts[i + 1]) for i in range(len(mid_verts) - 1)]
        )
        fl_mid.set_flowline_id(3)
        fl_t3 = pyflowline([pyedge(t3_verts[0], t3_verts[1])])
        fl_t3.set_flowline_id(4)
        fl_out = pyflowline(
            [pyedge(out_verts[i], out_verts[i + 1]) for i in range(len(out_verts) - 1)]
        )
        fl_out.set_flowline_id(5)

        graph = pyrivergraph([fl_t1, fl_t2, fl_mid, fl_t3, fl_out], pVertex_outlet=out_verts[-1])
        result = {fl.lFlowlineID: fl for fl in graph.enforce_min_edge_length(threshold)}

        # Headwater t1: first short edge kept, last edge >= threshold
        self.assertLess(result[1].aEdge[0].dLength, threshold)
        self.assertGreaterEqual(result[1].aEdge[-1].dLength, threshold)
        # Interior mid: both ends >= threshold
        self.assertGreaterEqual(result[3].aEdge[0].dLength, threshold)
        self.assertGreaterEqual(result[3].aEdge[-1].dLength, threshold)
        # Outlet out: first edge >= threshold, last short edge kept
        self.assertGreaterEqual(result[5].aEdge[0].dLength, threshold)
        self.assertLess(result[5].aEdge[-1].dLength, threshold)

    def test_enforce_min_edge_length_validation(self):
        """Test invalid distance threshold and invalid mode raise ValueError."""
        fl, verts = self._make_short_ended_flowline()
        graph = pyrivergraph([fl], pVertex_outlet=verts[-1])
        with self.assertRaises(ValueError):
            graph.enforce_min_edge_length(0.0)
        with self.assertRaises(ValueError):
            graph.enforce_min_edge_length(1000.0, mode="invalid")


if __name__ == "__main__":
    unittest.main()
