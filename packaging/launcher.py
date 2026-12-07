"""PyInstaller entry script for MyTTS.exe: runs mytts.app.main() and exits with its return code."""

from __future__ import annotations

import multiprocessing
import sys

from mytts.app import main

if __name__ == "__main__":
    # If a library starts a worker process, the frozen exe is re-launched for it; this runs the
    # worker instead of a second copy of the app. A no-op in the normal case.
    multiprocessing.freeze_support()
    sys.exit(main())
