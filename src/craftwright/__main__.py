"""``python -m craftwright`` and the Windows executable both start here.

With no arguments the page opens, which is what a double-click on the executable does. With
arguments it is the command line (``craftwright --help`` lists the commands).
"""

import sys

from craftwright.cli import main

if __name__ == "__main__":
    code = main(sys.argv[1:] or ["serve"])
    if code not in (0, 130) and getattr(sys, "frozen", False):
        # A window opened by a double-click closes the moment the program ends, taking the
        # error with it. With no console to read from there is nothing to wait for.
        try:
            input("Press Enter to close this window.")
        except (EOFError, KeyboardInterrupt):
            pass
    raise SystemExit(code)
