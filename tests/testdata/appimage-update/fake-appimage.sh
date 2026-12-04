#!/bin/sh
# A stand-in AppImage for tests/test_appimage_update.py: it records the environment
# it started in beside itself, then waits to be killed, as a running window would.
env > "$(dirname "$0")/started.env"
exec sleep 60
