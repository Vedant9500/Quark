#!/bin/sh
tail +3<$0|brotli -d|g++ -O3 -std=c++23 -march=native -xc++ -o/tmp/$$ -&&exec /tmp/$$
