from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(slots=True)
class Config:
    # --------------------------
    # Paths
    # --------------------------

    root = Path(__file__).parent.parent

    data_dir = root / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    cache_dir = data_dir / "cache"

    checkpoint_dir = root / "checkpoints"

    # --------------------------
    # Dataset
    # --------------------------

    dataset_name = "rahular/simple-wikipedia"

    seq_len = 512

    train_split = 0.99

    # --------------------------
    # Model
    # --------------------------

    vocab_size = 256

    embed_dim = 128

    num_heads = 4

    num_layers = 2

    # --------------------------
    # Diffusion
    # --------------------------

    timesteps = 1000

    # --------------------------
    # Training
    # --------------------------

    batch_size = 128

    epochs = 20

    lr = 3e-4

    num_workers = 1
    # --------------------------
    # Device
    # --------------------------

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )