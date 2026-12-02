# binary-mask-distance

A Python utility for comparing 2D binary segmentation masks using geometric and overlap-based metrics. It provides tools for affine alignment and shape similarity evaluation, including Dice, IoU, and Chamfer distance.

## Test in GitHub Codespaces

### 1. Create the Conda environment

```bash
conda env create -f environment.yml
```

### 2. Activate the environment

```bash
conda activate mask-distance
```

### 3. Run the tests

```bash
PYTHONPATH=src python -m pytest -v test
```

## Recreate the environment

If you need to update or recreate the environment:

```bash
conda env update -f environment.yml --prune
```
