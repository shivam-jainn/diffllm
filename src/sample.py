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
    dropout=0.0,
).to(device)

checkpoint = torch.load(
    cfg.checkpoint_dir / "best.pt",
    map_location=device,
)

model.load_state_dict(checkpoint["ema"])
model.eval()

# --------------------------------------------------
# Diffusion
# --------------------------------------------------

diffusion = Diffusion(
    DiffusionConfig(
        timesteps=cfg.timesteps,
        beta_schedule=cfg.beta_schedule,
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

        x = diffusion.denoise_step(
            model,
            x,
            t,
        )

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
