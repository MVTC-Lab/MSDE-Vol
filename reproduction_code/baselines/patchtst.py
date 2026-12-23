"""PatchTST builder used by the paper training and replay paths.

The original architecture is kept with its own layers and license at
publication_benchmark/third_party/patchtst_official/models/PatchTST.py.
The loader isolates the two upstream packages' absolute imports.
"""

import torch


def build_model(seed):
    from publication_benchmark.framework import model_config
    from publication_benchmark.framework import load_patchtst

    config = model_config("patchtst")
    config.seq_len = 96
    cls, _ = load_patchtst()
    net = cls(config)
    torch.manual_seed(seed)  # Preserve the original post-initialization reset.
    return net, vars(config)
