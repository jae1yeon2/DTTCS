#!/usr/bin/env python3
"""Transport-neutral entry point; one flight controller remains authoritative."""
from first_hover_ble import main
import sys

if __name__ == '__main__':
    sys.exit(main())
