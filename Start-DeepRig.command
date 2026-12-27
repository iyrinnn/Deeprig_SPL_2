#!/bin/sh
set -eu
cd "$(dirname "$0")"
docker compose up --build --wait deeprig
url="http://127.0.0.1:${DEEPRIG_PORT:-8000}"
echo "DeepRig is ready at $url"
if [ "$(uname)" = Darwin ]; then
    open "$url"
elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$url"
fi
