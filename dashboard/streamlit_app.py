"""The dashboard's entry point, local and public: ``streamlit run dashboard/streamlit_app.py``.

The public app installs only ``dashboard/requirements.txt``, not the project, so ``src/`` is
put on the path; ``gridcast.dashboard`` imports nothing else from ``gridcast``.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gridcast.dashboard.app import main  # noqa: E402

main()
