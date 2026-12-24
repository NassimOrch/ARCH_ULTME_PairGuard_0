from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class ProductQuantizer(nn.Module):
    """Differentiable product quantizer: split vectors into M learned subspaces."""
    def __init__(self, dim: int, subspaces: int = 4, centroids: int = 16, temperature: float = 0.25):
        super().__init__()
        if dim % subspaces:
            raise ValueError("dim must be divisible by PQ subspaces")
        self.dim, self.subspaces = int(dim), int(subspaces)
        self.subdim, self.centroids = dim // subspaces, int(centroids)
        self.temperature = float(temperature)
        self.codebooks = nn.Parameter(torch.randn(subspaces, centroids, self.subdim) * 0.02)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        chunks = x.reshape(*x.shape[:-1], self.subspaces, self.subdim)
        # Squared Euclidean assignment in each product subspace.
        dist = (chunks.unsqueeze(-2) - self.codebooks).square().sum(-1)
        probs = torch.softmax(-dist / max(self.temperature, 1e-4), dim=-1)
        hard_idx = dist.argmin(-1)
        hard = torch.nn.functional.one_hot(hard_idx, self.centroids).to(probs.dtype)
        assignments = hard.detach() - probs.detach() + probs
        quantized = torch.einsum("...mk,mkd->...md", assignments, self.codebooks)
        return quantized.reshape_as(x), hard_idx


class HNSWAuxiliaryIndex:
    """Deterministic multi-level HNSW-style graph for auxiliary HME retrieval.

    The index is deliberately bounded to the small learned HME codebook. It builds
    proximity links at several nested levels, greedily descends the upper levels,
    then performs bounded best-first expansion at level zero. Candidate embeddings
    are reranked with exact differentiable scores by HMEComposer.
    """
    def __init__(self, degree: int = 6, search_width: int = 12):
        self.degree = max(2, int(degree))
        self.search_width = max(self.degree, int(search_width))
        self.neighbors: torch.Tensor | None = None  # level-0 compatibility/inspection
        self.graphs: dict[int, torch.Tensor] = {}
        self.levels: torch.Tensor | None = None
        self.entry_point: int = 0
        self.max_level: int = 0
        self.vector_count = 0
        self.vector_version: int | None = None
        self.last_search_metrics: dict[str, float] = {}

    @torch.no_grad()
    def rebuild(self, vectors: torch.Tensor) -> None:
        v = F.normalize(vectors.detach().float(), dim=-1, eps=1e-8)
        n = v.size(0)
        self.graphs = {}
        if n == 0:
            self.neighbors = torch.empty((0, 0), dtype=torch.long)
            self.levels = torch.empty((0,), dtype=torch.long)
            self.vector_count = 0
            self.vector_version = getattr(vectors, "_version", None)
            self.max_level = 0
            self.entry_point = 0
            return

        # A deterministic geometric level assignment avoids hidden global RNG state.
        ranks = torch.arange(1, n + 1, device=v.device, dtype=torch.float32)
        level_values = torch.floor(-torch.log(ranks / float(n + 1)) /
                                   max(1e-6, math.log(float(self.degree)))).long()
        self.levels = level_values.clamp(min=0, max=8).cpu()
        self.max_level = int(self.levels.max().item())
        self.entry_point = int(torch.argmax(self.levels).item())

        similarities = v @ v.T
        similarities.fill_diagonal_(-torch.inf)
        for level in range(self.max_level + 1):
            members = torch.nonzero(self.levels.to(v.device) >= level,
                                    as_tuple=False).flatten()
            degree = min(self.degree, max(1, members.numel() - 1))
            graph = torch.full((n, degree), self.entry_point,
                               dtype=torch.long, device=v.device)
            if members.numel() > 1:
                sub = similarities[members][:, members].clone()
                local = torch.topk(sub, k=degree, dim=-1).indices
                directed = torch.zeros((n, n), dtype=torch.bool, device=v.device)
                directed[members.unsqueeze(1), members[local]] = True
                # Symmetrize links, then retain the highest-similarity neighbors.
                linked = directed | directed.T
                linked_scores = similarities.masked_fill(~linked, -torch.inf)
                linked_scores.fill_diagonal_(-torch.inf)
                graph = linked_scores.topk(k=degree, dim=-1).indices
                inactive = torch.ones((n,), dtype=torch.bool, device=v.device)
                inactive[members] = False
                if inactive.any():
                    graph[inactive] = self.entry_point
            self.graphs[level] = graph.cpu()
        self.neighbors = self.graphs[0]
        self.vector_count = n
        self.vector_version = getattr(vectors, "_version", None)

    @torch.no_grad()
    def search_batch(self, queries: torch.Tensor, vectors: torch.Tensor,
                     top_k: int = 8) -> torch.Tensor:
        current_version = getattr(vectors, "_version", None)
        if (self.neighbors is None or self.vector_count != vectors.size(0)
                or self.vector_version != current_version):
            self.rebuild(vectors)
        n = vectors.size(0)
        if n == 0:
            raise ValueError("HNSW index is empty")
        qshape = queries.shape[:-1]
        q = F.normalize(queries.detach().float().reshape(-1, queries.size(-1)),
                        dim=-1, eps=1e-8)
        v = F.normalize(vectors.detach().float(), dim=-1, eps=1e-8)
        graphs = {level: graph.to(q.device) for level, graph in self.graphs.items()}

        current = torch.full((q.size(0),), self.entry_point,
                             dtype=torch.long, device=q.device)
        # HNSW upper-layer greedy descent.
        for level in range(self.max_level, 0, -1):
            graph = graphs[level]
            for _ in range(max(2, min(8, self.search_width // self.degree))):
                neighbor_ids = graph[current]
                candidate_ids = torch.cat((current.unsqueeze(1), neighbor_ids), dim=1)
                candidate_scores = torch.einsum("qd,qkd->qk", q, v[candidate_ids])
                best_pos = candidate_scores.argmax(dim=-1, keepdim=True)
                best = candidate_ids.gather(1, best_pos).squeeze(1)
                if torch.equal(best, current):
                    break
                current = best

        # Bounded best-first expansion at level zero.
        graph0 = graphs[0]
        frontier = current.unsqueeze(1)
        visited = torch.zeros((q.size(0), n), dtype=torch.bool, device=q.device)
        visited.scatter_(1, frontier, True)
        rounds = max(2, min(8, math.ceil(math.log2(n + 1))))
        for _ in range(rounds):
            neighbors = graph0[frontier]
            candidates = torch.cat((frontier, neighbors.reshape(q.size(0), -1)), dim=1)
            scores = torch.einsum("qd,qkd->qk", q, v[candidates])
            keep = min(self.search_width, candidates.size(1))
            frontier = candidates.gather(1, scores.topk(keep, dim=-1).indices)
            visited.scatter_(1, frontier, True)

        # Exact reranking is restricted to graph-discovered candidates. A dense
        # all-vector scan is performed only for rows whose bounded graph search
        # failed to discover enough candidates for the requested shortlist.
        want = min(max(1, int(top_k)), n)
        counts = visited.sum(dim=-1)
        fallback_rows = counts < want
        chosen = torch.empty((q.size(0), want), dtype=torch.long, device=q.device)
        fast_rows = ~fallback_rows
        comparisons = 0

        if fast_rows.any():
            # Stable argsort places visited IDs first; only the first `want` are
            # gathered and reranked, avoiding the former unconditional Q x N scan.
            candidate_ids = torch.argsort(
                visited[fast_rows].to(torch.int8), dim=-1,
                descending=True, stable=True)[:, :want]
            candidate_vectors = v[candidate_ids]
            candidate_scores = torch.einsum("qd,qkd->qk", q[fast_rows], candidate_vectors)
            local_order = candidate_scores.topk(want, dim=-1).indices
            chosen[fast_rows] = candidate_ids.gather(1, local_order)
            comparisons += int(candidate_ids.numel())

        exact_fallback_count = int(fallback_rows.sum().item())
        if exact_fallback_count:
            fallback_scores = q[fallback_rows] @ v.T
            chosen[fallback_rows] = fallback_scores.topk(want, dim=-1).indices
            comparisons += exact_fallback_count * n

        self.last_search_metrics = {
            "queries": float(q.size(0)),
            "candidate_comparisons": float(comparisons),
            "possible_dense_comparisons": float(q.size(0) * n),
            "exact_fallback_rows": float(exact_fallback_count),
            "fast_graph_rows": float((~fallback_rows).sum().item()),
            "mean_visited_nodes": float(counts.float().mean().item()),
            "requested_candidates": float(want),
        }
        return chosen.reshape(*qshape, want)

