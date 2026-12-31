#!/usr/bin/env bash
set -euo pipefail
g++ -O3 -march=native -std=c++23 -Wall -Wextra -Wpedantic \
    -I../../include -pthread PrimeL01Q.cpp -o PrimeL01Q
./PrimeL01Q "$@"
