"""
python -m charts check ...     is a newer run out? (standard library only - see check.py)
python -m charts build ...     draw one part of one run of one model (needs requirements.txt - see build.py)
python -m charts publish ...   merge the parts of a run into its latest.json (see build.py)
The heavy modules are imported only for "build", so "check" runs on a bare runner in seconds.
"""

import sys


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "check":
        from .check import main as run
    elif cmd == "build":
        from .build import main as run
    elif cmd == "publish":
        from .build import main_publish as run
    else:
        raise SystemExit("usage: python -m charts check|build|publish [options]  (--help for each)")
    run(sys.argv[2:])


if __name__ == "__main__":
    main()
