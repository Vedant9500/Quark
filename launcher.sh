#!/bin/sh -e
t=`mktemp`
trap 'rm "$t"' 0
tail +6<"$0"|brotli -d|g++ -O3 -flto -std=c++23 -march=native -xc++ -o"$t" -
"$t";exit
