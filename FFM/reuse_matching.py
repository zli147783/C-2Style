"""Training-free reuse-aware calibrated matching, with a frozen sparse proxy graph.

Feature dissimilarity is only a proxy for incompatibility. Similar positions can
share any reference; this is deliberately not a one-to-one assignment solver.
"""
from dataclasses import asdict, dataclass
import math
from numbers import Integral
import time

import numpy as np
import torch
import torch.nn.functional as F

from FFM.matching import position_cost_columns, select_matches, validate_history, validate_match_options


@dataclass(frozen=True)
class ReuseOptions:
    enable_reuse_conflict: bool = False
    lambda_reuse: float = 0.05
    reuse_topk: int = 8
    reuse_negatives_per_query: int = 8
    reuse_negative_cos_threshold: float = 0.2
    reuse_refine_steps: int = 2
    reuse_graph_seed: int = 0

    @property
    def active(self):
        return self.enable_reuse_conflict and self.lambda_reuse > 0 and self.reuse_refine_steps > 0

    def validate(self):
        if not math.isfinite(self.lambda_reuse) or self.lambda_reuse < 0:
            raise ValueError("lambda_reuse must be finite and non-negative.")
        for name, minimum in (("reuse_topk", 1), ("reuse_negatives_per_query", 0),
                              ("reuse_refine_steps", 0), ("reuse_graph_seed", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if not math.isfinite(self.reuse_negative_cos_threshold) or not -1 <= self.reuse_negative_cos_threshold <= 1:
            raise ValueError("reuse_negative_cos_threshold must be finite and in [-1, 1].")

    def metadata(self):
        return dict(version="rcm_v1", **asdict(self)) if self.active else None


def reuse_options(args):
    return ReuseOptions(**{name: getattr(args, name, field.default)
                           for name, field in ReuseOptions.__dataclass_fields__.items()})


@torch.no_grad()
def build_negative_graph(features, negatives_per_query=8, threshold=0.2, seed=0,
                         chunk_size=256, sampling_rounds=4):
    """At most 4*K random probes per query, O(N*K*C) work, no N by N matrix.

    A private CPU generator preserves the diffusion RNG (CPU and CUDA).
    CPU float32 frozen features make saved graphs independent of GPU placement.
    """
    frozen = F.normalize(features.detach().to(device="cpu", dtype=torch.float32), dim=-1).clone()
    n = len(frozen)
    empty = torch.empty((0, 2), dtype=torch.long)
    if n < 2 or negatives_per_query == 0:
        return frozen, empty
    generator = torch.Generator(device="cpu").manual_seed(seed)
    edges = []
    for start in range(0, n, chunk_size):
        rows = torch.arange(start, min(n, start + chunk_size))
        found = [set() for _ in rows]
        for _ in range(sampling_rounds):
            probes = torch.randint(n, (len(rows), negatives_per_query), generator=generator)
            # Only sampled dot products, with bounded [chunk, K, C] temporaries.
            cosine = (frozen[rows, None] * frozen[probes]).sum(-1)
            valid = (cosine < threshold) & (rows[:, None] != probes)
            for offset, i in enumerate(rows.tolist()):
                for u in probes[offset][valid[offset]].tolist():
                    if len(found[offset]) < negatives_per_query:
                        found[offset].add(u)
        edges.extend((min(i, u), max(i, u)) for i, neighbors in zip(rows.tolist(), found) for u in neighbors)
    return frozen, torch.tensor(sorted(set(edges)), dtype=torch.long).reshape(-1, 2)


def canonical_edges(edges, n):
    edges = torch.as_tensor(edges, dtype=torch.long, device="cpu").reshape(-1, 2)
    if edges.numel() and ((edges < 0).any() or (edges >= n).any()):
        raise ValueError("Negative graph index out of bounds.")
    edges = edges.sort(dim=1).values
    return torch.unique(edges[edges[:, 0] != edges[:, 1]], dim=0)


def discrete_energy(base_scores, matches, edges, lambda_reuse):
    """Full fixed objective -mean(B) + lambda_reuse * conflicts / |E|."""
    conflict = np.mean(matches[edges[:, 0]] == matches[edges[:, 1]]) if len(edges) else 0.0
    return float(-np.mean(base_scores, dtype=np.float64) + lambda_reuse * conflict)


def refine_candidates(initial, candidates, base, raw, accepted, edges, lambda_reuse,
                      steps=2):
    """Sequential ICM with strict improvement, current-choice ties, full E audit.

    Candidate column zero MUST contain the current match. Invalid candidates
    have B=-inf. All arrays live on CPU; graph edges are counted once in E and
    once at each endpoint in the local neighborhood. N is ALL content positions.
    """
    m = np.asarray(initial, dtype=np.int64).copy()
    candidates = np.asarray(candidates, dtype=np.int64)
    base = np.asarray(base, dtype=np.float64)
    raw = np.asarray(raw)
    accepted = np.asarray(accepted, dtype=bool)
    if not np.array_equal(candidates[:, 0], m):
        raise ValueError("Candidate zero must be the initial correspondence.")
    e = canonical_edges(edges, len(m)).numpy()
    e = e[accepted[e[:, 0]] & accepted[e[:, 1]]]
    slots = np.zeros(len(m), dtype=np.int64)
    selected_b = base[:, 0].copy()
    energy = discrete_energy(selected_b, m, e, lambda_reuse)
    initial_energy = energy
    conflict_before = float(np.mean(m[e[:, 0]] == m[e[:, 1]])) if len(e) else 0.0
    trace = [energy]
    updates = 0
    if len(e) and lambda_reuse > 0 and steps > 0:
        neighbors = [[] for _ in m]
        for i, u in e:
            neighbors[i].append(u)
            neighbors[u].append(i)
        scale = lambda_reuse * len(m) / len(e)
        for _ in range(steps):
            changed = False
            for i in np.flatnonzero(accepted):
                counts = (m[np.asarray(neighbors[i], dtype=np.int64), None] == candidates[i]).sum(0)
                values = base[i] - scale * counts
                best = int(values.argmax())
                if not values[best] > values[slots[i]]:
                    continue
                old_m, old_b, old_slot = m[i], selected_b[i], slots[i]
                m[i], selected_b[i], slots[i] = candidates[i, best], base[i, best], best
                proposed = discrete_energy(selected_b, m, e, lambda_reuse)
                # Check the actual complete objective for EVERY accepted update.
                if proposed > energy:
                    m[i], selected_b[i], slots[i] = old_m, old_b, old_slot
                    continue
                energy = proposed
                trace.append(energy)
                updates += 1
                changed = True
            if not changed:
                break
    selected_raw = raw[np.arange(len(m)), slots]
    diagnostics = dict(reuse_edges=len(e), reuse_conflict_before=conflict_before,
        reuse_conflict_after=float(np.mean(m[e[:, 0]] == m[e[:, 1]])) if len(e) else 0.0,
        reuse_energy_before=initial_energy, reuse_energy_after=energy,
        reuse_energy_delta=energy-initial_energy, reuse_energy_trace=trace,
        reuse_accepted_updates=updates, reuse_changed_fraction=float(np.mean(m != initial)),
        acceptance_rate=float(accepted.mean()), raw_cosine_mean=float(selected_raw.mean()),
        raw_cosine_min=float(selected_raw.min()), raw_cosine_max=float(selected_raw.max()))
    return m, selected_raw, diagnostics


@torch.no_grad()
def select_feature_matches(content, reference, match_metric="csls", csls_k=10,
                           lambda_pos=0., history=None, grid_shape=None, reference_shape=None,
                           history_identity=None, round_index=0, diagnostics=None,
                           options=ReuseOptions(), acceptance_threshold=.4, graph=None,
                           graph_factory=None, chunk_size=256):
    """Feature rows are already L2 normalized. Never allocate full GPU S or D.

    The disabled fast return uses the exact original selector and never invokes
    graph/candidate code. Active CSLS statistics use ALL content rows (dim=0).
    History is read once; candidate D remains fixed throughout internal scans.
    """
    options.validate()
    if not options.active:
        return select_matches(content @ reference.t(), match_metric, csls_k, lambda_pos,
            history, grid_shape, reference_shape, history_identity, round_index, diagnostics)
    validate_match_options(match_metric, csls_k, lambda_pos)
    if content.ndim != 2 or reference.ndim != 2 or not len(content) or not len(reference):
        raise ValueError("Expected nonempty feature rows for one batch item.")
    n, refs = len(content), len(reference)
    k = min(options.reuse_topk, refs)
    active_pos = False
    if lambda_pos:
        if grid_shape is None or reference_shape is None or math.prod(grid_shape) != n or math.prod(reference_shape) != refs:
            raise ValueError("Feature and history grid mismatch.")
        validate_history(history, grid_shape, reference_shape, history_identity, round_index)
        active_pos = history is not None and bool(history["valid"].any())
    if content.is_cuda:
        torch.cuda.synchronize(content.device)
    started = time.perf_counter()
    if graph is None:
        if round_index > 0 and graph_factory is None:
            raise ValueError("Later RCM rounds require the frozen first-round graph.")
        graph = graph_factory() if graph_factory else build_negative_graph(content,
            options.reuse_negatives_per_query, options.reuse_negative_cos_threshold, options.reuse_graph_seed)[1]
    graph = canonical_edges(graph, n)
    graph_seconds = time.perf_counter()-started
    if not len(graph):
        # An empty graph takes the exact legacy numeric path as requested.
        # The legacy fallback can allocate its original full similarity matrix.
        legacy = {}
        result = select_matches(content @ reference.t(), match_metric, csls_k, lambda_pos,
            history, grid_shape, reference_shape, history_identity, round_index, legacy)
        raw = result[2]
        accepted = torch.ones_like(raw, dtype=torch.bool) if acceptance_threshold is None else ~(raw < acceptance_threshold)
        energy = legacy.get("L_corr", float(-raw.double().mean()))
        if diagnostics is not None:
            diagnostics.update(legacy, position_active=active_pos, reuse_enabled=True,
                reuse_skipped="empty_graph", reuse_edges=0, reuse_conflict_before=0., reuse_conflict_after=0.,
                reuse_energy_before=energy, reuse_energy_after=energy, reuse_energy_delta=0.,
                reuse_energy_trace=[energy], reuse_accepted_updates=0, reuse_changed_fraction=0.,
                acceptance_rate=float(accepted.float().mean()), raw_cosine_mean=float(raw.mean()),
                raw_cosine_min=float(raw.min()), raw_cosine_max=float(raw.max()),
                reuse_extra_seconds=graph_seconds, reuse_graph_seconds=graph_seconds,
                reuse_candidate_seconds=0., selection_seconds=time.perf_counter()-started, L_corr=energy)
        return result
    candidate_seconds = 0.
    dtype = torch.float64 if content.dtype == torch.float64 else torch.float32
    device = content.device
    best_b = torch.full((n,), -torch.inf, dtype=dtype, device=device)
    best_j = torch.zeros(n, dtype=torch.long, device=device)
    best_raw = torch.empty(n, dtype=content.dtype, device=device)
    best_r = torch.empty(n, dtype=dtype, device=device)
    top_b = torch.full((n, k), -torch.inf, dtype=dtype, device=device)
    top_j = torch.zeros((n, k), dtype=torch.long, device=device)
    top_raw = torch.empty((n, k), dtype=content.dtype, device=device)
    top_r = torch.empty((n, k), dtype=dtype, device=device)
    costs = iter(position_cost_columns(history, grid_shape, refs, device=device, dtype=dtype)) if active_pos else iter(())
    next_cost = next(costs, None)
    rows = torch.arange(n, device=device)
    for start in range(0, refs, chunk_size):
        end = min(refs, start + chunk_size)
        s = content @ reference[start:end].t()
        r = s.to(dtype)
        if match_metric == "csls":
            r = r - .5 * r.topk(min(csls_k, n), dim=0).values.mean(0)
        b = r.clone()
        while next_cost is not None and next_cost[0] < end:
            j, d = next_cost
            b[:, j-start] -= lambda_pos * d
            next_cost = next(costs, None)
        values, local = b.max(1)
        improve = values > best_b  # first reference wins exact argmax ties
        best_b[improve] = values[improve]
        best_j[improve] = (local + start)[improve]
        best_raw[improve] = s[rows, local][improve]
        best_r[improve] = r[rows, local][improve]
        if len(graph):
            if content.is_cuda:
                torch.cuda.synchronize(device)
            candidate_started = time.perf_counter()
            # Keep B Top-K first, then apply the ORIGINAL cosine gate.
            vals, idx = b.topk(min(k, end-start), dim=1)
            merged = torch.cat((top_b, vals), 1)
            top_b, slots = merged.topk(k, dim=1)
            top_j = torch.cat((top_j, idx+start), 1).gather(1, slots)
            top_raw = torch.cat((top_raw, s.gather(1, idx)), 1).gather(1, slots)
            top_r = torch.cat((top_r, r.gather(1, idx)), 1).gather(1, slots)
            if content.is_cuda:
                torch.cuda.synchronize(device)
            candidate_seconds += time.perf_counter()-candidate_started
    if content.is_cuda:
        torch.cuda.synchronize(device)
    selection_seconds = time.perf_counter()-started
    refine_started = time.perf_counter()
    accepted = torch.ones(n, dtype=torch.bool, device=device) if acceptance_threshold is None else ~(best_raw < acceptance_threshold)
    edges = graph
    a_cpu = accepted.cpu()
    edges = edges[a_cpu[edges[:, 0]] & a_cpu[edges[:, 1]]]
    # Current correspondence is always an eligible candidate, even if outside K.
    eligible = torch.ones_like(top_raw, dtype=torch.bool) if acceptance_threshold is None else ~(top_raw < acceptance_threshold)
    top_b.masked_fill_(~eligible, -torch.inf)
    candidates = torch.cat((best_j[:, None], top_j), 1).cpu().numpy() if len(edges) else best_j[:, None].cpu().numpy()
    base = torch.cat((best_b[:, None], top_b), 1).cpu().numpy() if len(edges) else best_b[:, None].cpu().numpy()
    raw = torch.cat((best_raw[:, None], top_raw), 1).cpu().numpy() if len(edges) else best_raw[:, None].cpu().numpy()
    initial = best_j.cpu().numpy()
    final, final_raw, report = refine_candidates(initial, candidates, base, raw,
        a_cpu.numpy(), edges, options.lambda_reuse, options.reuse_refine_steps)
    if diagnostics is not None:
        selected_slot = (candidates == final[:, None]).argmax(1)
        candidate_r = torch.cat((best_r[:, None], top_r), 1) if len(edges) else best_r[:, None]
        selected_r = candidate_r.cpu().numpy()[np.arange(n), selected_slot]
        selected_b = base[np.arange(n), selected_slot]
        diagnostics.update(report, position_active=active_pos, selection_seconds=selection_seconds,
            reuse_extra_seconds=graph_seconds+candidate_seconds+time.perf_counter()-refine_started,
            reuse_graph_seconds=graph_seconds, reuse_candidate_seconds=candidate_seconds,
            L_data=float(-selected_r.mean()), L_pos=float(((selected_r-selected_b)/lambda_pos).mean()) if lambda_pos else 0.,
            L_corr=report["reuse_energy_after"], reuse_enabled=True)
    final = torch.as_tensor(final, device=device, dtype=torch.long)
    # Read S at NEW indices, preserving its original dtype for gate/weight.
    # Gather stored ORIGINAL S entries at the final indices (never B or V).
    raw_scores = torch.as_tensor(final_raw, device=device, dtype=content.dtype)
    return rows, final, raw_scores
