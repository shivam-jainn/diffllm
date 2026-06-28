from dataclasses import dataclass

import torch


@dataclass(slots=True)
class DiffusionConfig:

    timesteps: int = 1000

    beta_start: float = 1e-4

    beta_end: float = 0.02

    device: torch.device = torch.device("cpu")


class Diffusion:

    def __init__(self, cfg: DiffusionConfig):

        self.cfg = cfg

        # βₜ

        self.betas = torch.linspace(
            cfg.beta_start,
            cfg.beta_end,
            cfg.timesteps,
            device=cfg.device,
        )

        # αₜ

        self.alphas = 1.0 - self.betas

        # ᾱₜ

        self.alpha_hat = torch.cumprod(
            self.alphas,
            dim=0,
        )

        # √ᾱₜ

        self.sqrt_alpha_hat = torch.sqrt(
            self.alpha_hat
        )

        # √(1-ᾱₜ)

        self.sqrt_one_minus_alpha_hat = torch.sqrt(
            1.0 - self.alpha_hat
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