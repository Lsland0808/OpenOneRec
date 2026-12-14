import sys
from recif.trainer import train

train(sys.argv[1], "--smoke" in sys.argv)
