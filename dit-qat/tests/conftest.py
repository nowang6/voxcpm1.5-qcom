"""pytest 共享配置：把子工程目录加入 sys.path，使 `import dit_qat` 可用（与 model-export 同手法）。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
