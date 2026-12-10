"""Train the lighting and clutter variant using the same split and seed as the baseline."""

from train_local import run_training


if __name__ == "__main__":
    run_training(augmented=True)
