#!/usr/bin/env bash
set -euo pipefail

if (($# < 2)); then
  echo "Usage: $0 COLAB_SESSION MOUSE_GET_COMMAND [ARGS...]" >&2
  exit 2
fi

session=$1
shift
python3 - "$@" <<'PY' | colab exec -s "$session" --timeout 0
import sys

# repr transports arguments as Python literals, with no remote shell interpolation.
print(f"mouse_get_args = {sys.argv[1:]!r}")
print("""
import subprocess
import sys

command = [sys.executable, "-m", "mouse_get", *mouse_get_args]
with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                      text=True, bufsize=1) as child:
    for line in child.stdout:
        print(line, end="", flush=True)
    if child.wait():
        raise subprocess.CalledProcessError(child.returncode, command)
""")
PY
