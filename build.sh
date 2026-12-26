#!/bin/sh

set -x

cc -o main main.c -lm -O3
cc -o gates gates.c -lm -O3
