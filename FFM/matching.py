"""Coordinate selection from a content-by-reference cosine similarity matrix."""

import os
import math
from numbers import Integral

import torch


def validate_match_options(match_metric="cosine", csls_k=10, lambda_pos=0.0):
    if match_metric not in ("cosine", "csls"):
        raise ValueError("match_metric must be 'cosine' or 'csls'.")
    if isinstance(csls_k, bool) or not isinstance(csls_k, Integral) or csls_k <= 0:
        raise ValueError("csls_k must be a positive integer.")
    if isinstance(lambda_pos, bool) or not isinstance(lambda_pos, (int, float)) or not math.isfinite(lambda_pos) or lambda_pos < 0:
        raise ValueError("lambda_pos must be finite and non-negative.")
    if lambda_pos > 0 and match_metric != "csls":
        raise ValueError("Positive lambda_pos requires match_metric='csls'.")


def match_cache_root(root, match_metric="cosine", csls_k=10, lambda_pos=0.0):
    """Keep legacy cosine paths; never fall back from CSLS to cosine caches."""
    validate_match_options(match_metric, csls_k, lambda_pos)
    base = os.fspath(root) if match_metric == "cosine" else os.path.join(root, f"csls_k{csls_k}")
    return os.path.join(base, f"pos_{float(lambda_pos).hex()}") if lambda_pos else base


def validate_history(history, grid_shape, reference_shape, identity, round_index):
    """Missing history is legal; supplied, incompatible history is an error."""
    if history is None:
        return
    if round_index <= 0:
        raise ValueError("The first outer round cannot have previous-round history.")
    if not isinstance(history, dict):
        raise ValueError("Corrupt history: expected a mapping with identity, grids and tensors.")
    if identity is None or history.get("identity") != identity:
        raise ValueError("Incompatible history identity (pair/configuration/preprocessing/reference).")
    if history.get("round") != round_index - 1:
        raise ValueError("History must come from the immediately previous outer round.")
    if history.get("grid_shape") != list(grid_shape) or history.get("reference_shape") != list(reference_shape):
        raise ValueError("Incompatible history grid or reference index geometry.")
    indices, valid = history.get("matches"), history.get("valid")
    count, refs = math.prod(grid_shape), math.prod(reference_shape)
    if not isinstance(indices, torch.Tensor) or indices.dtype != torch.long or indices.shape != (count,):
        raise ValueError("Corrupt history matches.")
    if not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool or valid.shape != (count,):
        raise ValueError("Corrupt history validity mask.")
    if (indices < 0).any() or (indices >= refs).any():
        raise ValueError("History reference indices out of bounds.")


def position_cost_columns(history, grid_shape, reference_count, *, device, dtype):
    """Yield exact D[:, j], retaining every valid historical content position.

    Nearest-point set distance is related to Fan et al., A Point Set Generation
    Network for 3D Object Reconstruction from a Single Image, CVPR 2017:
    https://openaccess.thecvf.com/content_cvpr_2017/html/Fan_A_Point_Set_CVPR_2017_paper.html
    This outer-correspondence regularizer is NOT full bidirectional Chamfer.
    Exact grouped nearest distances use at most [Nc, 128] temporary entries;
    one column is live at a time, never an [Nc, Nm, Nc] tensor. No new dependency.
    """
    import numpy as np

    height, width = grid_shape
    indices = history["matches"].detach().cpu().numpy()
    valid = history["valid"].detach().cpu().numpy()
    y, x = np.divmod(np.arange(height * width), width)
    y, x = y / max(height - 1, 1), x / max(width - 1, 1)
    for reference in np.unique(indices[valid]):
        positions = np.flatnonzero((indices == reference) & valid)
        distance = np.full(height * width, np.inf)
        for start in range(0, len(positions), 128):
            selected = positions[start:start + 128]
            squared = (y[:, None] - y[selected]) ** 2 + (x[:, None] - x[selected]) ** 2
            np.minimum(distance, squared.min(axis=1), out=distance)
        yield int(reference), torch.as_tensor(distance, device=device, dtype=dtype)


@torch.no_grad()
def select_matches(similarity, match_metric="cosine", csls_k=10, lambda_pos=0.0,
                   history=None, grid_shape=None, reference_shape=None,
                   history_identity=None, round_index=0, diagnostics=None):
    """Return content indices, selected reference indices, and RAW cosine scores.

    CSLS: Conneau et al., Word Translation Without Parallel Data, ICLR 2018,
    section 2.3, equation (6): https://arxiv.org/abs/1710.04087.
    For a fixed content row, argmax(2*S-r_content-r_reference) equals
    argmax(S-0.5*r_reference). Calibration changes coordinates only.
    """
    validate_match_options(match_metric, csls_k, lambda_pos)
    if similarity.ndim != 2 or 0 in similarity.shape:
        raise ValueError("Expected a non-empty [content positions, reference positions] matrix.")

    if match_metric == "cosine":
        # Preserve the original dtype, reduction, and score-gather order.
        reference_indices = similarity.argmax(dim=-1)
    else:
        calibration = similarity.float() if similarity.dtype in (torch.float16, torch.bfloat16) else similarity
        k_eff = min(csls_k, similarity.shape[0])
        reference_density = calibration.topk(k_eff, dim=0).values.mean(dim=0)
        # Same numeric path as the existing CSLS when lambda_pos=0; do not even
        # inspect history in that case. This simplification is only one-way.
        ranking = calibration - 0.5 * reference_density.unsqueeze(0)
        active = False
        if lambda_pos > 0:
            if grid_shape is None or reference_shape is None or math.prod(grid_shape) != similarity.shape[0] or math.prod(reference_shape) != similarity.shape[1]:
                raise ValueError("Content and reference grid shapes must match the similarity matrix.")
            if len(grid_shape) != 2 or len(reference_shape) != 2 or min(*grid_shape, *reference_shape) <= 0:
                raise ValueError("Grid dimensions must be positive.")
            validate_history(history, grid_shape, reference_shape, history_identity, round_index)
            active = history is not None and bool(history["valid"].any())
            if active:
                for j, costs in position_cost_columns(history, grid_shape, similarity.shape[1], device=ranking.device, dtype=ranking.dtype):
                    ranking[:, j].sub_(lambda_pos * costs)
        reference_indices = ranking.argmax(dim=1)
        if diagnostics is not None:
            rows = torch.arange(similarity.shape[0], device=similarity.device)
            selected_r = calibration[rows, reference_indices] - 0.5 * reference_density[reference_indices]
            objective = ranking[rows, reference_indices]
            diagnostics.update(position_active=active, L_data=float(-selected_r.mean()),
                               L_pos=float(((selected_r - objective) / lambda_pos).mean()) if lambda_pos else 0.0,
                               L_corr=float(-objective.mean()))

    content_indices = torch.arange(similarity.shape[0], device=similarity.device)
    raw_scores = similarity[content_indices, reference_indices]
    return content_indices, reference_indices, raw_scores
