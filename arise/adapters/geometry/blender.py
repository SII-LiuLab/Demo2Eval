"""Run synchronous owned Blender programs without entering GUI/audio shutdown."""

from __future__ import annotations

import os
import runpy
import sys
import traceback


def main():
    boundary = sys.argv.index("--")
    program = sys.argv[boundary + 1]
    sys.argv = [sys.argv[0], "--", *sys.argv[boundary + 2 :]]
    code = 0
    try:
        runpy.run_path(program, run_name="__main__")
    except SystemExit as error:
        code = error.code if isinstance(error.code, int) else 0 if error.code is None else 1
        if isinstance(error.code, str):
            print(error.code, file=sys.stderr)
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
    # Programs finish exports synchronously. The Runner validates their bytes and
    # reaps owned descendants; a GUI/audio teardown hang must not hide that result.
    os._exit(code if 0 <= code <= 255 else 1)


if __name__ == "__main__":
    main()
