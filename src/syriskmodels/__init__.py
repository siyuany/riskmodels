# -*- encoding: utf-8 -*-
__version__ = '0.3.1'

import syriskmodels.contrib as contrib
import syriskmodels.datasets as datasets
import syriskmodels.detector as detector
import syriskmodels.evaluate as evaluate
import syriskmodels.logging as logging
import syriskmodels.models as models
import syriskmodels.rule as rule
import syriskmodels.scorecard as scorecard
import syriskmodels.stability as stability
import syriskmodels.utils as utils

from .contrib.config import ScorecardConfig
from .datasets import load_creditcard, load_germancredit
from .detector import detect
from .evaluate import gains_table
from .evaluate import ks_score
from .evaluate import model_eval
from .models import stepwise_lr
from .scorecard import make_scorecard
from .scorecard import woebin
from .scorecard import woebin_breaks
from .scorecard import woebin_plot
from .scorecard import woebin_ply
from .scorecard import woebin_psi
from .stability import StabilityConfig
from .stability import compute_stability
from .utils import monotonic
from .utils import sample_stats

__all__ = [
    'contrib', 'datasets', 'detector', 'evaluate', 'logging', 'models', 'rule', 'scorecard',
    'utils', 'detect', 'gains_table', 'ks_score', 'model_eval', 'stepwise_lr',
    'make_scorecard', 'woebin', 'woebin_breaks', 'woebin_plot', 'woebin_ply',
    'woebin_psi', 'stability', 'StabilityConfig', 'compute_stability',
    'ScorecardConfig',
    'monotonic', 'sample_stats',
    'load_creditcard', 'load_germancredit'
]
