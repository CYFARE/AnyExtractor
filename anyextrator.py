#!/usr/bin/env python3
"""AnyExtrator launcher wrapper.

Runs AnyExtrator directly from a source checkout without installing the
package:

    python anyextrator.py
    python anyextrator.py process --help
    python anyextrator.py doctor
"""

from __future__ import annotations

import sys

from anyextrator.cli import main

if __name__ == "__main__":
    sys.exit(main())
