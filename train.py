"""Compatibility launcher for ``python train.py``."""

from src.train import main


if __name__ == "__main__":
    raise SystemExit(main())

