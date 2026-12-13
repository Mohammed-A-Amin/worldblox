#!/bin/sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=.:research/berkeley/accuracy-pilot:research/transfer/return-roofs:build/berkeley-campus-detail:/private/tmp/worldblox-native-deps-IwptJI
export OPENBLAS_NUM_THREADS=1
exec /private/tmp/worldblox-rohit-test-env-ublrKx/bin/python "$@"
