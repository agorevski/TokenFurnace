from src.topology import parse_topo_matrix, rank_gpu_subsets

TOPO = """
\x1b[32m\tGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m
GPU0\t X \tNV2\tNODE\tNODE\t0-35\t0\t\tN/A
GPU1\tNV2\t X \tNODE\tNODE\t0-35\t0\t\tN/A
GPU2\tNODE\tNODE\t X \tNV2\t0-35\t0\t\tN/A
GPU3\tNODE\tNODE\tNV2\t X \t0-35\t0\t\tN/A

Legend:
  X    = Self
  NV#  = Connection traversing a bonded set of # NVLinks
"""


def test_parse_topology_with_ansi_and_legend():
    topo = parse_topo_matrix(TOPO)
    assert topo.n_gpus == 4
    assert topo.links[0][1] == "NV2"
    assert topo.links[2][3] == "NV2"
    assert topo.links[0][2] == "NODE"
    assert topo.nvlink_pairs == [(0, 1), (2, 3)]


def test_rank_gpu_subsets_prefers_fast_pair():
    topo = parse_topo_matrix(TOPO)
    assert rank_gpu_subsets(1, topo)[0] == [3]
    ranked2 = rank_gpu_subsets(2, topo)
    assert ranked2[:2] == [[2, 3], [0, 1]]
    assert rank_gpu_subsets(4, topo)[0] == [0, 1, 2, 3]
