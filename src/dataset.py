from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import Dataset
from datasets import load_dataset

from config import Config


class ByteDataset(Dataset):

    def __init__(
        self,
        config: Config,
        train: bool = True,
    ):

        self.cfg = config

        self.cfg.raw_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.processed_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.cache_dir.mkdir(parents=True, exist_ok=True)

        self.raw_file = (
            self.cfg.raw_dir / "wiki.txt"
        )

        self.tensor_file = (
            self.cfg.processed_dir / "wiki.pt"
        )

        self.data = self._load()

        split = int(
            len(self.data) * self.cfg.train_split
        )

        if train:
            self.data = self.data[:split]
        else:
            self.data = self.data[split:]

    # -------------------------------------------------

    def _download(self):

        print("Downloading dataset...")

        ds = load_dataset(
            self.cfg.dataset_name,
            split="train",
            cache_dir=str(self.cfg.cache_dir),
        )

        text = "\n".join(
            row["text"]
            for row in ds
        )

        self.raw_file.write_text(
            text,
            encoding="utf-8",
        )

        return text

    # -------------------------------------------------

    def _load(self):

        if self.tensor_file.exists():

            print(
                "Loading encoded tensor..."
            )

            return torch.load(
                self.tensor_file,
                map_location="cpu",
            )

        if self.raw_file.exists():

            print(
                "Loading cached text..."
            )

            text = self.raw_file.read_text(
                encoding="utf-8",
            )

        else:

            text = self._download()

        print("Encoding bytes...")

        encoded = torch.tensor(
            list(text.encode("utf-8")),
            dtype=torch.long,
        )

        print("Saving tensor cache...")

        torch.save(
            encoded,
            self.tensor_file,
        )

        return encoded

    # -------------------------------------------------

    def __len__(self):
        return len(self.data) // self.cfg.seq_len
    # -------------------------------------------------

    def __getitem__(
        self,
        index: int,
    ) -> Dict[str, torch.Tensor]:

        start = torch.randint(
            0,
            len(self.data) - self.cfg.seq_len - 1,
            (),
        ).item()

        ids = self.data[
            start : start + self.cfg.seq_len
        ]

        return {
            "ids": ids,
        }

    # -------------------------------------------------

    def encode(
        self,
        text: str,
    ):

        return torch.tensor(
            list(text.encode("utf-8")),
            dtype=torch.long,
        )

    # -------------------------------------------------

    def decode(
        self,
        ids,
    ):

        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()

        return bytes(ids).decode(
            "utf-8",
            errors="ignore",
        )