from config import Config
from train import Trainer


def main():

    cfg = Config()

    trainer = Trainer(cfg)

    trainer.fit()


if __name__ == "__main__":
    main()