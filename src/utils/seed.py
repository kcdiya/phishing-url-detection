"""Global reproducibility helper. Called at the start of every training
script so results, GA runs and CV splits are deterministic (Sec 3.6 of the
interim report: 'reliability... fixed random seeds')."""
import os
import random

import numpy as np


def set_global_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass
