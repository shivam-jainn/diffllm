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

    embed_dim = 256

    num_heads = 8

    num_layers = 6

    dropout = 0.1

    # --------------------------
    # Diffusion
    # --------------------------

    timesteps = 1000

    beta_schedule = "cosine"

    # --------------------------
    # Training
    # --------------------------

    batch_size = 64

    epochs = 100

    lr = 1e-4

    weight_decay = 0.01

    ema_decay = 0.9999

    num_workers = 1

    sample_every = 5

    log_every = 100
    # --------------------------
    # Device
    # --------------------------

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )