"""Compatibility entry point for the original prediction command."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predict import main, predict


if __name__ == "__main__":
    main()
