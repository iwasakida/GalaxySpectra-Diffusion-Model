"""Train and sample the galaxy spectrum diffusion model."""

import argparse
from pathlib import Path

import torch
from ema_pytorch import EMA
from torch.utils.data import DataLoader, Dataset

import numpy as np
from denoising_diffusion_pytorch import GaussianDiffusion1D, Unet1D


class GalaxySpectra(Dataset):
    def __init__(self, path, length):
        if path.suffix != ".npy":
            raise ValueError("--data must be a .npy file")
        self.spectra = np.load(path, mmap_mode="r", allow_pickle=False)
        if self.spectra.ndim not in (2, 3) or self.spectra.shape[1:] not in ((length,), (1, length)):
            raise ValueError(f"Expected a NumPy array with shape (N, {length}) or (N, 1, {length})")
        if self.spectra.dtype.kind not in "uif":
            raise ValueError("Spectra must have a real numeric dtype")

    def __len__(self):
        return len(self.spectra)

    def __getitem__(self, index):
        flux = np.array(self.spectra[index], dtype=np.float32, copy=True)
        if not np.isfinite(flux).all() or flux.min() < 0 or flux.max() > 1:
            raise ValueError(f"Training row {index} must contain finite flux values in [0, 1]")
        return torch.from_numpy(flux.reshape(1, -1))


def build(config, sampling_steps=None):
    if sampling_steps is not None and not 1 <= sampling_steps <= config["timesteps"]:
        raise ValueError("Sampling steps must be between 1 and the training timesteps")
    network = Unet1D(dim=config["dim"], dim_mults=(1, 2, 4, 8), channels=1)
    return GaussianDiffusion1D(
        network, seq_length=config["size"], timesteps=config["timesteps"],
        sampling_timesteps=sampling_steps, objective="pred_noise",
    )


def device_for(selected):
    if selected == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(selected)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".pt.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def cycle(loader):
    while True:
        yield from loader


def train(args):
    if args.size % 8 or args.size < 8 or args.dim < 8 or args.dim % 8:
        raise ValueError("Size and model width must be positive multiples of 8")
    if args.lr <= 0:
        raise ValueError("Learning rate must be positive")
    checkpoint_path = args.output / "model-latest.pt"
    if checkpoint_path.exists() and args.resume is None:
        raise ValueError(f"{checkpoint_path} exists. Specify --resume or use a new output directory.")

    config = dict(size=args.size, dim=args.dim, timesteps=args.timesteps)
    checkpoint = load_checkpoint(args.resume) if args.resume else None
    if checkpoint and checkpoint.get("config", config) != config:
        raise ValueError("Training size, model width and timestep count must match the checkpoint")
    step = checkpoint["step"] if checkpoint else 0
    if step >= args.steps:
        raise ValueError("--steps must exceed the checkpoint step")

    device = device_for(args.device)
    model = build(config).to(device)
    ema = EMA(model, beta=0.995, update_every=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["opt"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        if amp and checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])

    dataset = GalaxySpectra(args.data, args.size)
    if len(dataset) == 0:
        raise ValueError("The training dataset is empty")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, pin_memory=device.type == "cuda")
    batches = cycle(loader)
    args.output.mkdir(parents=True, exist_ok=True)
    model.train()
    for step in range(step + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for _ in range(args.accumulate):
            batch = next(batches).to(device)
            with torch.autocast(device.type, enabled=amp):
                loss = model(batch) / args.accumulate
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at step {step}")
            scaler.scale(loss).backward()
            total += loss.detach()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        ema.update()
        if step == 1 or step % args.save_every == 0 or step == args.steps:
            print(f"step {step}/{args.steps} loss={total.item():.6f}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(checkpoint_path, dict(
                config=config, step=step, model=model.state_dict(), ema=ema.state_dict(),
                opt=optimizer.state_dict(), scaler=scaler.state_dict(),
            ))


def sample(args):
    checkpoint = load_checkpoint(args.checkpoint)
    config = checkpoint.get("config", dict(size=4000, dim=64, timesteps=1000))
    steps = args.sampling_steps or min(250, config["timesteps"])
    device = device_for(args.device)
    model = build(config, steps).to(device)
    model.load_state_dict(checkpoint["model"])
    if not args.raw_weights:
        ema = EMA(model, beta=0.995, update_every=10).to(device)
        ema.load_state_dict(checkpoint["ema"])
        model = ema.ema_model
    model.eval()
    if args.output.suffix != ".npy" or args.output.exists():
        raise ValueError("--output must be a new .npy file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".npy.tmp")
    try:
        result = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.float32, shape=(args.count, config["size"]),
        )
        with torch.inference_mode():
            for start in range(0, args.count, args.batch_size):
                count = min(args.batch_size, args.count - start)
                result[start:start + count] = model.sample(batch_size=count).cpu().numpy()[:, 0]
        result.flush()
        del result
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train a new model or resume from a checkpoint")
    training.add_argument("--data", type=Path, required=True, help="training-only .npy array")
    training.add_argument("--output", type=Path, default=Path("results"))
    training.add_argument("--resume", type=Path, help="checkpoint to resume")
    training.add_argument("--steps", type=positive_int, required=True, help="total optimizer steps")
    training.add_argument("--save-every", type=positive_int, default=1000)
    training.add_argument("--batch-size", type=positive_int, default=16)
    training.add_argument("--accumulate", type=positive_int, default=2)
    training.add_argument("--size", type=positive_int, default=4000, help="number of wavelength bins")
    training.add_argument("--dim", type=positive_int, default=64, help="base U-Net width")
    training.add_argument("--timesteps", type=positive_int, default=1000)
    training.add_argument("--lr", type=float, default=8e-5)
    training.add_argument("--amp", action="store_true", help="enable CUDA mixed precision")
    training.set_defaults(run=train)

    sampling = commands.add_parser("sample", help="generate samples without training data")
    sampling.add_argument("--checkpoint", type=Path, required=True)
    sampling.add_argument("--output", type=Path, required=True, help="new .npy file for generated spectra")
    sampling.add_argument("--count", type=positive_int, default=4)
    sampling.add_argument("--batch-size", type=positive_int, default=4)
    sampling.add_argument("--sampling-steps", type=positive_int, help="set DDIM or full DDPM steps")
    sampling.add_argument("--raw-weights", action="store_true", help="sample using the non-EMA model")
    sampling.set_defaults(run=sample)
    for subparser in (training, sampling):
        subparser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        subparser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    try:
        args.run(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
