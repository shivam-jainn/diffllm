import copy
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import Config
from dataset import ByteDataset
from diffusion import Diffusion, DiffusionConfig
from model import DiffusionTransformer


class EMA:
    """Exponential Moving Average of model parameters."""

    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()

    @torch.no_grad()
    def update(self):
        for s_param, m_param in zip(
            self.shadow.parameters(),
            self.model.parameters(),
        ):
            s_param.data.mul_(self.decay).add_(
                m_param.data,
                alpha=1 - self.decay,
            )

    def state_dict(self):
        return self.shadow.state_dict()


class Trainer:

    def __init__(self, cfg: Config):

        self.cfg = cfg

        self.device = cfg.device

        print(f"\nUsing device: {self.device}\n")

        #
        # Dataset
        #

        self.train_dataset = ByteDataset(
            cfg,
            train=True,
        )

        self.val_dataset = ByteDataset(
            cfg,
            train=False,
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            persistent_workers=True,
            pin_memory=False,
        )

        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            persistent_workers=True,
            pin_memory=False,
        )

        self.model = DiffusionTransformer(
            vocab_size=cfg.vocab_size,
            seq_len=cfg.seq_len,
            embed_dim=cfg.embed_dim,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
        ).to(self.device)

        self.ema = EMA(
            self.model,
            decay=cfg.ema_decay,
        )

        self.diffusion = Diffusion(
            DiffusionConfig(
                timesteps=cfg.timesteps,
                beta_schedule=cfg.beta_schedule,
                device=self.device,
            )
        )

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=cfg.epochs,
            eta_min=cfg.lr * 0.1,
        )

        self.criterion = nn.MSELoss()

        self.ckpt_dir = cfg.checkpoint_dir
        self.ckpt_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.latest = self.ckpt_dir / "latest.pt"
        self.best = self.ckpt_dir / "best.pt"
        self.best_loss = float("inf")
        self.start_epoch = 0

        self.load_checkpoint()

        params = sum(
            p.numel()
            for p in self.model.parameters()
        )

        print(f"\nParameters: {params:,}\n")

    # ------------------------------------------------

    def load_checkpoint(self):

        if not self.latest.exists():
            print("No checkpoint found. Starting fresh.\n")
            return

        checkpoint = torch.load(
            self.latest,
            map_location=self.device,
        )

        try:
            self.model.load_state_dict(
                checkpoint["model"]
            )

            if "ema" in checkpoint:
                self.ema.shadow.load_state_dict(
                    checkpoint["ema"]
                )
            else:
                self.ema.shadow.load_state_dict(
                    checkpoint["model"]
                )

            self.optimizer.load_state_dict(
                checkpoint["optimizer"]
            )

            self.scheduler.load_state_dict(
                checkpoint["scheduler"]
            )

            self.best_loss = checkpoint["best_loss"]

            self.start_epoch = checkpoint["epoch"] + 1

            print(
                f"Loaded checkpoint "
                f"(epoch {self.start_epoch})"
            )

        except (RuntimeError, KeyError) as e:
            print(
                f"Checkpoint incompatible ({e}). "
                f"Starting fresh."
            )
            self.best_loss = float("inf")
            self.start_epoch = 0

    # ------------------------------------------------

    def save_checkpoint(
        self,
        epoch,
        loss,
    ):

        checkpoint = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "best_loss": self.best_loss,
        }

        torch.save(
            checkpoint,
            self.latest,
        )

        if loss < self.best_loss:

            self.best_loss = loss

            torch.save(
                checkpoint,
                self.best,
            )

            print(
                "New best model saved!"
            )

    # ------------------------------------------------

    def train_epoch(self):

        self.model.train()

        running_loss = 0.0

        progress = tqdm(
            self.train_loader,
            leave=False,
        )

        for i, batch in enumerate(progress):

            ids = batch["ids"].to(
                self.device
            )

            clean = self.model.embed_tokens(ids)

            t = self.diffusion.sample_timesteps(
                ids.shape[0]
            )

            noisy, noise = self.diffusion.add_noise(
                clean,
                t,
            )

            pred = self.model(
                noisy,
                t,
            )

            loss = self.criterion(
                pred,
                noise,
            )

            self.optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                1.0,
            )

            self.optimizer.step()

            self.ema.update()

            running_loss += loss.item()

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        return running_loss / len(
            self.train_loader
        )

    # ------------------------------------------------

    @torch.no_grad()
    def validate(self):

        self.model.eval()

        total = 0.0

        for batch in self.val_loader:

            ids = batch["ids"].to(
                self.device
            )

            clean = self.model.embed_tokens(ids)

            t = self.diffusion.sample_timesteps(
                ids.shape[0]
            )

            noisy, noise = self.diffusion.add_noise(
                clean,
                t,
            )

            pred = self.model(
                noisy,
                t,
            )

            loss = self.criterion(
                pred,
                noise,
            )

            total += loss.item()

        return total / len(
            self.val_loader
        )

    # ------------------------------------------------

    @torch.no_grad()
    def sample_text(self):

        self.ema.shadow.eval()

        x = torch.randn(
            1,
            self.cfg.seq_len,
            self.cfg.embed_dim,
            device=self.device,
        )

        for step in reversed(
            range(self.cfg.timesteps)
        ):

            t = torch.full(
                (1,),
                step,
                device=self.device,
                dtype=torch.long,
            )

            x = self.diffusion.denoise_step(
                self.ema.shadow,
                x,
                t,
            )

        embedding_table = (
            self.ema.shadow.embed.weight
        )

        import torch.nn.functional as F

        x_norm = F.normalize(x, dim=-1)
        emb_norm = F.normalize(
            embedding_table, dim=-1
        )

        similarity = x_norm @ emb_norm.T

        ids = similarity.argmax(dim=-1)

        return ids.squeeze(0).cpu()

    # ------------------------------------------------

    def fit(self):

        for epoch in range(
            self.start_epoch,
            self.cfg.epochs,
        ):

            print()
            print("=" * 70)
            print(
                f"Epoch "
                f"{epoch+1}/"
                f"{self.cfg.epochs}"
            )
            print("=" * 70)

            train_loss = self.train_epoch()

            val_loss = self.validate()

            self.scheduler.step()

            print()
            print(
                f"Train: {train_loss:.6f}"
            )
            print(
                f"Valid: {val_loss:.6f}"
            )
            print(
                f"LR: "
                f"{self.scheduler.get_last_lr()[0]:.2e}"
            )

            self.save_checkpoint(
                epoch,
                val_loss,
            )

            if (
                epoch + 1
            ) % self.cfg.sample_every == 0:

                print(
                    "\n--- Sample ---"
                )

                ids = self.sample_text()

                from dataset import ByteDataset

                ds = ByteDataset(
                    self.cfg,
                    train=False,
                )

                text = ds.decode(ids)

                print(text[:500])
                print(
                    "--- End Sample ---\n"
                )
