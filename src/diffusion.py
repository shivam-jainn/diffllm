import math
from dataclasses import dataclass

import torch


@dataclass(slots=True)
class DiffusionConfig:

    timesteps: int = 1000

    beta_start: float = 1e-4

    beta_end: float = 0.02

    beta_schedule: str = "cosine"

    device: torch.device = torch.device("cpu")


class Diffusion:

    def __init__(self, cfg: DiffusionConfig):

        self.cfg = cfg

        if cfg.beta_schedule == "cosine":
            self.betas = self._cosine_schedule(
                cfg.timesteps,
            )
        else:
            self.betas = torch.linspace(
                cfg.beta_start,
                cfg.beta_end,
                cfg.timesteps,
                device=cfg.device,
            )

        self.betas = self.betas.to(cfg.device)

        # αₜ
        self.alphas = 1.0 - self.betas

        # ᾱₜ
        self.alpha_hat = torch.cumprod(
            self.alphas,
            dim=0,
        )

        # √ᾱₜ
        self.sqrt_alpha_hat = torch.sqrt(
            self.alpha_hat
        )

        # √(1-ᾱₜ)
        self.sqrt_one_minus_alpha_hat = torch.sqrt(
            1.0 - self.alpha_hat
        )

    @staticmethod
    def _cosine_schedule(
        timesteps: int,
        s: float = 0.008,
    ) -> torch.Tensor:

        steps = timesteps + 1

        t = torch.linspace(
            0,
            timesteps,
            steps,
        )

        alphas_cumprod = (
            torch.cos(
                (t / timesteps + s)
                / (1 + s)
                * math.pi
                * 0.5
            )
            ** 2
        )

        alphas_cumprod = (
            alphas_cumprod / alphas_cumprod[0]
        )

        betas = 1.0 - (
            alphas_cumprod[1:]
            / alphas_cumprod[:-1]
        )

        return torch.clip(
            betas,
            0.0001,
            0.9999,
        )

    # ------------------------------------------------

    def sample_timesteps(
        self,
        batch_size: int,
    ):

        return torch.randint(
            low=0,
            high=self.cfg.timesteps,
            size=(batch_size,),
            device=self.cfg.device,
        )

    # ------------------------------------------------

    def add_noise(
        self,
        x,
        t,
    ):

        noise = torch.randn_like(x)

        sqrt_alpha_hat = self.sqrt_alpha_hat[t]

        sqrt_one_minus_alpha_hat = (
            self.sqrt_one_minus_alpha_hat[t]
        )

        while len(sqrt_alpha_hat.shape) < len(x.shape):

            sqrt_alpha_hat = (
                sqrt_alpha_hat.unsqueeze(-1)
            )

            sqrt_one_minus_alpha_hat = (
                sqrt_one_minus_alpha_hat.unsqueeze(-1)
            )

        noisy = (
            sqrt_alpha_hat * x
            +
            sqrt_one_minus_alpha_hat * noise
        )

        return noisy, noise

    # ------------------------------------------------

    @torch.no_grad()
    def denoise_step(
        self,
        model,
        x,
        t,
    ):

        alpha = self.alphas[t]
        alpha_hat = self.alpha_hat[t]
        beta = self.betas[t]

        pred_noise = model(x, t)

        coef = (1.0 - alpha) / torch.sqrt(
            1.0 - alpha_hat
        )

        x = (x - coef * pred_noise) / torch.sqrt(
            alpha
        )

        if t > 0:
            x = x + torch.sqrt(beta) * torch.randn_like(
                x
            )

        return x
