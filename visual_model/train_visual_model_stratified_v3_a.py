import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from visual_model.v3_training import run_training


if __name__ == "__main__":
    run_training("v3_a")
