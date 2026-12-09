#!/bin/sh
# Compatibility entry point; the Node builder also works directly on Windows.
set -eu
exec node "$(dirname "$0")/build.mjs"
