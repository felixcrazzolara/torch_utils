"""
A module containing utility funtions for training neural networks with PyTorch.
"""


import os
import random

import numpy as np
from omegaconf import DictConfig
import torch
import torch.nn as nn


def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)


def save_model(model: nn.Module, cfg: DictConfig, suffix: str = ''):
    """
    Saves the given model.

    Args:
        model: The model to save.
        cfg: The global configuration.
        suffix: Suffix to use for the checkpoint filename.
    """
    if suffix == '':
        model_file_name: str = f'{cfg.trainer.algorithm}.pt'
    else:
        model_file_name: str = f'{cfg.trainer.algorithm}_{suffix}.pt'
    os.makedirs(cfg.logging.model_path, exist_ok=True)
    model_path: str = f'{cfg.logging.model_path}/{model_file_name}'
    torch.save(model.state_dict(), model_path)
    print(f"Saved the model as '{model_path}'.")
