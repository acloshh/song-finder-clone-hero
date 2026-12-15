"""Backward-compatible lightweight facade re-exporting ml/pipeline/* modules."""
from pipeline import *  # noqa: F401,F403
from pipeline.audio_io import _soft_limit_stereo  # noqa: F401
from pipeline.beat_grid import (  # noqa: F401
    _align_downbeat,
    _beat_grid_alignment_err,
    _best_phase_for_dt,
    _build_elastic_bar_beats,
    _build_steady_beats,
)
from pipeline.drums_pipeline import (  # noqa: F401
    _apply_section_drum_dynamics,
    _viterbi_cymbal_hits,
)
