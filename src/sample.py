import torch
import torch.nn.functional as F

from config import Config
from diffusion import Diffusion, DiffusionConfig
from model import DiffusionTransformer
from dataset import ByteDataset

cfg = Config()
device = cfg.device

# --------------------------------------------------
# Dataset
# --------------------------------------------------

dataset = ByteDataset(cfg, train=False)

# --------------------------------------------------
# Model
# --------------------------------------------------

model = DiffusionTransformer(
    vocab_size=cfg.vocab_size,
    seq_len=cfg.seq_len,
    embed_dim=cfg.embed_dim,
    num_heads=cfg.num_heads,
    num_layers=cfg.num_layers,
).to(device)

checkpoint = torch.load(
    cfg.checkpoint_dir / "best.pt",
    map_location=device,
)

model.load_state_dict(checkpoint["model"])
model.eval()

# --------------------------------------------------
# Diffusion
# --------------------------------------------------

diffusion = Diffusion(
    DiffusionConfig(
        timesteps=cfg.timesteps,
        device=device,
    )
)


# --------------------------------------------------
# Reverse Diffusion Sampling
# --------------------------------------------------

@torch.inference_mode()
def sample():

    x = torch.randn(
        1,
        cfg.seq_len,
        cfg.embed_dim,
        device=device,
    )

    for step in reversed(range(cfg.timesteps)):

        if step % 100 == 0:
            print(f"Timestep {step}")

        t = torch.full(
            (1,),
            step,
            device=device,
            dtype=torch.long,
        )

        pred_noise = model(x, t)

        alpha = diffusion.alphas[step]
        alpha_hat = diffusion.alpha_hat[step]
        beta = diffusion.betas[step]

        coef = (1.0 - alpha) / torch.sqrt(1.0 - alpha_hat)

        x = (x - coef * pred_noise) / torch.sqrt(alpha)

        if step > 0:
            x = x + torch.sqrt(beta) * torch.randn_like(x)

    return x


# --------------------------------------------------
# Embedding -> Byte IDs
# --------------------------------------------------

@torch.inference_mode()
def decode_embeddings(embeddings):

    embedding_table = model.embed.weight

    embeddings = F.normalize(
        embeddings,
        dim=-1,
    )

    embedding_table = F.normalize(
        embedding_table,
        dim=-1,
    )

    similarity = embeddings @ embedding_table.T

    ids = similarity.argmax(dim=-1)

    return ids


# --------------------------------------------------
# Generate
# --------------------------------------------------

@torch.inference_mode()
def generate():

    embeddings = sample()

    ids = decode_embeddings(embeddings)

    text = dataset.decode(ids.squeeze(0))

    return text


if __name__ == "__main__":

    print("\nGenerating...\n")

    text = generate()

    print("-" * 80)
    print(text)
    print("-" * 80)