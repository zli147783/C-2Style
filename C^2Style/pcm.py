"""Position-Consistent Matching (PCM): existing cross-round position constraints.

Matching beta (legacy lambda_pos) and latent spatial lambda remain separate.
All functions below are aliases, preserving the existing arithmetic and state.
"""
from FFM.matching import position_cost_columns, validate_history
from .spatial_position_loss import POLICY as SPATIAL_POLICY
from .spatial_position_loss import attach as install
from .spatial_position_loss import proximal_step, smooth_border_mask

__all__ = ['position_cost_columns', 'validate_history', 'SPATIAL_POLICY',
           'install', 'proximal_step', 'smooth_border_mask']
