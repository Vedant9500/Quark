#!/bin/sh
set -eu

make quark nano-bench
./quark bench
python3 tests/uci.py ./quark
check_perft() {
    expected=$1
    shift
    for engine in ./quark ./quark-nano-bench; do
        actual=$("$engine" perft "$@" | awk 'END{print $1}')
        if [ "$actual" != "$expected" ]; then
            echo "$engine perft $* returned $actual, expected $expected" >&2
            exit 1
        fi
    done
}
check_perft 197281 4
check_perft 4865609 5
# Quiet and capture promotions for each color.
check_perft 548 3 'bn6/kpP5/p7/2K5/8/8/8/8 w - - 0 1'
check_perft 1266 3 '4k3/8/8/8/8/8/6p1/4K2R b - - 0 1'
# En passant capturing a checker, and en passant exposing a rook.
check_perft 217 3 'k7/8/8/3pP3/4K3/8/8/8 w - d6 0 1'
check_perft 743 3 'k7/8/8/2KpP2r/8/8/8/8 w - d6 0 1'
# Double check, double push blocking a rook, and a knight check.
check_perft 263 3 'k3r3/8/8/8/1b6/8/8/4K3 w - - 0 1'
check_perft 506 3 '8/3p4/8/k6R/8/8/8/K7 b - - 0 1'
check_perft 228 3 'k7/8/8/8/8/5n2/8/4K3 w - - 0 1'

echo 'Full and minified nano passed perft'

# Match nano's aspiration window and pseudo-legal move generation. Filtering
# illegal evasions earlier can change the selection order of equal scores.
reference=$(mktemp)
trap 'rm -f "$reference"' EXIT
g++ -std=c++23 -Isrc -pthread tests/tt.cpp -o "$reference"
"$reference"
g++ -DOB_TEST -DNDEBUG -std=c++23 -O3 -march=native -pthread src/main.cpp -o "$reference"
"$reference" test
g++ -DOB_TEST -DCHECK_MINI -DNDEBUG -std=c++23 -O3 -march=native -pthread src/main.cpp -o "$reference"
"$reference" test
nodes=$("$reference" bench | awk 'END{print $1}')
mini_nodes=$(./quark-nano-bench bench | awk 'END{print $1}')
if [ -z "$nodes" ] || [ "$nodes" != "$mini_nodes" ]; then
    echo "Minified bench $mini_nodes does not match reference bench $nodes" >&2
    exit 1
fi
echo "Nano and reference bench both searched $nodes nodes"

make tcec nano
wc -c quark-tcec quark-nano
test "$(wc -c < quark-nano)" -le 4096

# Mini's exported weights are optional in a clean checkout.
if test -f nnue/build/mini_net.bin && test -f nnue/build/mini_meta.h; then
    make mini
    python3 tests/packed.py --mini
else
    python3 tests/packed.py
fi
