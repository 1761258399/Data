"""Immutable trial policy. No Slicer or hardware dependencies."""
from dataclasses import dataclass, asdict
import hashlib
import json
import numpy as np


@dataclass(frozen=True)
class ControlProfile:
    state_mean: bool = False
    process_covariance: bool = False
    feedforward: bool = False
    feedforward_confidence: bool = False
    feedback_gain_schedule: bool = False
    propagation_mode: str = 'full_residual'
    fixed_feedforward_weight: float = 1.
    fixed_feedback_gain: float = 1.
    control_gain: float = .4
    raw_blend: float = .5
    gain_floor: float = .2
    gain_scale: float = 1.
    residual_clip_mm: float = .35
    max_relative_authority: float = .5
    uncertainty_ref: float = .1
    training_increment_limit: float = .5
    zero_bias: bool = True
    prevent_axis_reversal: bool = True
    lqr_ff_max: float = .08
    lqr_residual_clip_mm: float = .35
    mode: str = 'ukf'
    measurement_policy: str = 'raw_single_v1'
    feedback_state_source: str = 'posterior'

    def __post_init__(self):
        if self.propagation_mode not in ('full_residual', 'zero_reference_proxy'):
            raise ValueError('Unknown residual propagation mode')
        if self.measurement_policy not in ('raw_single_v1','legacy_mixed_v0'):
            raise ValueError('Unknown measurement policy')
        if self.feedback_state_source not in ('posterior','measured'):
            raise ValueError('Unknown matched feedback state source')
        for key, value in asdict(self).items():
            if isinstance(value, (int, float)) and not np.isfinite(value):
                raise ValueError('Nonfinite profile value: ' + key)
        for key in ('fixed_feedforward_weight', 'fixed_feedback_gain', 'control_gain',
                    'gain_floor', 'gain_scale', 'residual_clip_mm',
                    'max_relative_authority', 'lqr_ff_max', 'lqr_residual_clip_mm'):
            if getattr(self, key) < 0:
                raise ValueError('Negative profile value: ' + key)
        if not 0 <= self.raw_blend <= 1 or not 0 <= self.fixed_feedforward_weight <= 1:
            raise ValueError('Invalid blend or feedforward weight')
        if self.uncertainty_ref <= 0 or self.training_increment_limit <= 0:
            raise ValueError('Uncertainty reference and training limit must be positive')

    @property
    def snapshot(self):
        return asdict(self)

    @property
    def digest(self):
        raw = json.dumps(self.snapshot, sort_keys=True, separators=(',', ':'), allow_nan=False)
        return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:20]

    @property
    def uses_prediction(self):
        return any((self.state_mean, self.process_covariance, self.feedforward,
                    self.feedback_gain_schedule))

    def adopted_statistics(self, prediction):
        """A disabled channel is exactly zero, even if an invalid model was queried."""
        zero = np.zeros(4)
        if not prediction.get('prediction_valid', False):
            return zero.copy(), zero.copy()
        prefix = 'raw_' if self.propagation_mode == 'full_residual' else ''
        try:
            mean = np.asarray(prediction[prefix + 'residual_mean'], float).reshape(4)
            var = np.asarray(prediction[prefix + 'residual_var'], float).reshape(4)
        except (KeyError, TypeError, ValueError):
            return zero.copy(), zero.copy()
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(var)) or np.any(var < 0):
            return zero.copy(), zero.copy()
        return (mean.copy() if self.state_mean else zero.copy(),
                var.copy() if self.process_covariance else zero.copy())
