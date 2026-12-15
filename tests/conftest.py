import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
# Tests train in this process, and the v1 regression compares accuracies exactly;
# v1 ran on one CPU thread, and other thread counts can change float summation order.
torch.set_num_threads(1)
