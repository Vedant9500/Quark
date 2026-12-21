#!/bin/sh
python3 -c 'import sys,brotli;sys.stdout.buffer.write(brotli.compress(sys.stdin.buffer.read(),mode=2,quality=11))'
