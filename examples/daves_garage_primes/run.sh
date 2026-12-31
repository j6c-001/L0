#!/usr/bin/env bash
set -euo pipefail
g++ -O3 -march=native -std=c++23 -Wall -Wextra -Wpedantic \
    -I../../include -pthread PrimeL0.cpp -o PrimeL0
./PrimeL0 "$@"
