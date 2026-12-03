
#!/usr/bin/env bash

set -e

echo "Creating Conda environment..."

conda env create -f environment.yml

echo "Activating Conda environment..."

eval "$(conda shell.bash hook)" && conda activate mask-distance

echo "Running tests..."

PYTHONPATH=src python -m pytest -v test

echo "All tests passed!"
