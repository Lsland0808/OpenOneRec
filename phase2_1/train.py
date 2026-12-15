import os
import sys
from pathlib import Path

# A running Bash queue may have already buffered the launcher before a stop request.
root = os.environ.get("TIGER_ROOT")
if root and (Path(root) / f"stop-after-beauty.{os.getppid()}").exists():
    sys.exit("Beauty-only queue: RecIF training disabled for this launcher.")

from recif.trainer import train

train(sys.argv[1], "--smoke" in sys.argv)
