import sys
from recif.evaluation import evaluate

evaluate(sys.argv[1], "--smoke" in sys.argv)
