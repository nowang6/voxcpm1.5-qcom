"""pytest 共享配置：把仓根加入 sys.path，使 `from vae import ...` 可用。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
