# Galaxy spectrum diffusion model

English · [日本語](README.ja.md)

Train an unconditional diffusion model on one-dimensional galaxy spectra and generate new spectra on the same wavelength grid. The model uses a 1D U-Net and defaults to 4,000 wavelength bins.

## Install

Use Python 3.12. Create a virtual environment from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Prepare the input

Provide a NumPy `.npy` array of shape `(N, L)` or `(N, 1, L)`. Each row must be finite, normalized to `[0, 1]`, and sampled on the same wavelength grid. Preserve the grid and normalization metadata alongside your data. The script models flux values and does not infer wavelengths, masks or inverse variances. Split galaxies before preprocessing or training, and pass only the training array.

## Train and generate

```sh
python diffusion.py train --data data/train.npy --output results --steps 10000
python diffusion.py sample --checkpoint results/model-latest.pt --output samples/spectra.npy --count 16
```

Samples are stored as a float32 array of shape `(count, L)`. The output filename must be new. The generator uses exponential-moving-average weights by default and runs up to 250 DDIM steps. Full DDPM sampling uses the same step count as training.

To continue a run, supply the checkpoint and the new total optimizer step count. Repeat any nondefault model size, width or timestep options from the initial run.

```sh
python diffusion.py train --data data/train.npy --output results \
  --resume results/model-latest.pt --steps 20000
```

The default device is CUDA when available and CPU otherwise. Use `--size L` to train on a different grid length that is a multiple of eight. Use `--amp` for CUDA mixed precision. Run `python diffusion.py train --help` or `python diffusion.py sample --help` for all arguments.

## Provenance

Based on Phil Wang's [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch), pinned to the version used by the original experiment. The historical vendored copy and its [MIT notice](THIRD_PARTY_LICENSE.txt) are preserved in repository history and the retained license file. The original data and checkpoints were unavailable for verification. The maintained entry point is [diffusion.py](diffusion.py).
