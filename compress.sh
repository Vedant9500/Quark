#!/bin/bash
# Package only a complete payload. A failed filter must not replace a working engine.
set -euo pipefail
out=$1
mode=$2
case "$out:$mode" in
    quark-nano:native|quark-nano:portable|quark-tcec:tcec) ;;
    *) echo "Invalid target or mode: $out $mode" >&2; exit 1 ;;
esac
command -v brotli >/dev/null || { echo 'The launcher requires the brotli CLI' >&2; exit 1; }
tmp=$(mktemp "$out.XXXXXX")
trap 'rm -f "$tmp"' EXIT

cat launcher.sh >"$tmp"
./mini "$mode" | python3 -c '
import sys
try:
    import brotli
except ImportError:
    sys.exit("The build requires the Python brotli module")
source = sys.stdin.buffer.read()
if not source.startswith(b"#include"):
    sys.exit("Missing or invalid minifier output")
sys.stdout.buffer.write(brotli.compress(source, mode=brotli.MODE_FONT, quality=11))
' >>"$tmp"

size=$(wc -c <"$tmp")
if [[ $mode != tcec ]] && (( size > 4096 )); then
    echo "$out is $size bytes (limit 4096)" >&2
    exit 1
fi
chmod 755 "$tmp"
mv -f "$tmp" "$out"
wc -c "$out"
