"""Conflict-Aware Matching (CAM): paper names for the existing CSLS + RCM code.

These are aliases to the maintained implementations, not new scoring rules.
Features passed to select_correspondences must already be row-wise normalized.
The returned confidence is raw cosine at the final correspondence.
"""
from FFM.matching import select_matches as select_initial_matches
from FFM.reuse_matching import (
    ReuseOptions as CAMOptions,
    build_negative_graph,
    refine_candidates,
    select_feature_matches as select_correspondences,
)


def configure(args, spec):
    """Forward the existing RCM flags without changing their names or defaults."""
    for name, field in CAMOptions.__dataclass_fields__.items():
        setattr(args, name, spec['args'].get(name, field.default))
    CAMOptions(**{name: getattr(args, name) for name in CAMOptions.__dataclass_fields__}).validate()


__all__ = ['CAMOptions', 'select_initial_matches', 'select_correspondences',
           'build_negative_graph', 'refine_candidates', 'configure']
