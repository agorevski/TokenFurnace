from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


@dataclass
class Topology:
    n_gpus: int
    links: list[list[str]]
    nvlink_pairs: list[tuple[int, int]]


def _clean(s: str) -> str:
    return _ANSI_RE.sub("", s).strip()


def parse_topo_matrix(text: str) -> Topology:
    rows: dict[int, list[str]] = {}
    gpu_cols: list[int] = []
    started = False
    for raw in text.splitlines():
        line = _clean(raw)
        if not line:
            if started:
                continue
            continue
        if line.lower().startswith("legend"):
            break
        parts = re.split(r"\s+", line)
        if "GPU0" in parts and not gpu_cols and not any(tok in {"X", "PIX", "PXB", "PHB", "NODE", "SYS"} or tok.startswith("NV") for tok in parts[1:]):
            gpu_cols = [int(p[3:]) for p in parts if p.startswith("GPU") and p[3:].isdigit()]
            started = True
            continue
        if parts and parts[0].startswith("GPU") and parts[0][3:].isdigit():
            started = True
            gpu = int(parts[0][3:])
            links = []
            for token in parts[1:]:
                if len(links) >= max(len(gpu_cols), gpu + 1, 1) and token in {"CPU", "NUMA", "GPU"}:
                    break
                if token in {"X", "PIX", "PXB", "PHB", "NODE", "SYS"} or token.startswith("NV"):
                    links.append(token)
                if len(gpu_cols) and len(links) >= len(gpu_cols):
                    break
            rows[gpu] = links
    n = max(max(rows.keys(), default=-1) + 1, len(gpu_cols))
    matrix = [["" for _ in range(n)] for _ in range(n)]
    for i, links in rows.items():
        for j, link in enumerate(links[:n]):
            matrix[i][j] = link
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if matrix[i][j].startswith("NV") or matrix[j][i].startswith("NV"):
                pairs.append((i, j))
    return Topology(n_gpus=n, links=matrix, nvlink_pairs=pairs)


def _link_score(link: str) -> int:
    if link.startswith("NV"):
        m = re.search(r"\d+", link)
        return 100 + (int(m.group(0)) if m else 1)
    return {"PIX": 40, "PXB": 30, "PHB": 20, "NODE": 10, "SYS": 1, "X": 0, "": 0}.get(link, 0)


def rank_gpu_subsets(k: int, topology: Topology, preferred: list[list[int]] | None = None) -> list[list[int]]:
    if k < 1 or k > topology.n_gpus:
        return []
    preferred = preferred or ([[3], [2, 3], [0, 1, 2, 3], [0, 1]] if topology.n_gpus >= 4 else [])
    pref_rank = {tuple(p): i for i, p in enumerate(preferred) if len(p) == k}

    def score(subset: tuple[int, ...]) -> tuple[int, int, int, tuple[int, ...]]:
        if subset in pref_rank:
            pref = 10_000 - pref_rank[subset]
        else:
            pref = 0
        link_sum = 0
        for a, b in itertools.combinations(subset, 2):
            link_sum += max(_link_score(topology.links[a][b]), _link_score(topology.links[b][a]))
        contains_fast_pair = int(any(set(pair).issubset(subset) for pair in topology.nvlink_pairs))
        gpu_bias = sum(10 if g in (2, 3) else 0 for g in subset)
        return pref, contains_fast_pair, link_sum + gpu_bias, tuple(-g for g in subset)

    combos = list(itertools.combinations(range(topology.n_gpus), k))
    combos.sort(key=score, reverse=True)
    return [list(c) for c in combos]
