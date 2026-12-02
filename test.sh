
#!/usr/bin/env bash

set -e

# echo "Activating Conda environment..."

# conda activate mask-distance

echo "Running tests..."

PYTHONPATH=src python -m pytest -v test

echo "All tests passed!"
