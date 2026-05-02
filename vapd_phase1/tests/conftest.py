import sys
from pathlib import Path

# Allow `pytest vapd_phase1/tests` without editable install
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
