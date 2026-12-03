"""python -m mascot_studio 実行用エントリポイント。"""

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
