"""Umber Finch check.

Clones the Umber-Finch-check repository next to this repository, or pulls it if it's already there, and runs its check.
"""

import importlib
from pathlib import Path
import sys

from agx_scripts.git.clone import clone_or_pull

REPO_DIR: Path = Path(__file__).resolve().parent.parent.parent
GIT_DIR: Path = REPO_DIR.parent
UMBER_SCRIPT_DIR: Path = GIT_DIR / "Umber-Finch-check"
UMBER_URL: str = "https://github.com/LayoutXML/Umber-Finch-check.git"


def main() -> int:
    """Clone or pull the repository of the check, and run the check.

    :return: exit code of the check
    """
    if not clone_or_pull(UMBER_URL, UMBER_SCRIPT_DIR):
        print("Updating the check failed. Using the existing version.", file=sys.stderr)
    # The module is available only after the cloning.
    sys.path.insert(0, str(UMBER_SCRIPT_DIR))
    return importlib.import_module("umber_finch_check").main()


if __name__ == "__main__":
    sys.exit(main())
