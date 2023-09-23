import sys
sys.path.append('/home/iwasakidk/Diffusion_model/denoising-diffusion-pytorch-main/')

import torch
from denoising_diffusion_pytorch import Unet, GaussianDiffusion

import torch
import torchvision
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from torch.utils.data import Dataset
from torchvision.io import read_image
import random
import torchaudio
import pandas as pd
import scipy

import torch
from denoising_diffusion_pytorch import Unet1D, GaussianDiffusion1D, Trainer1D, Dataset1D
import numpy as np

train = np.load('/home/iwasakidk/data/train.npy')
test = np.load('/home/iwasakidk/data/test.npy')

Spectra_data = np.vstack([train, test])

Spectra_data = torch.tensor(Spectra_data)

Spectra_data = Spectra_data.view(Spectra_data.shape[0], 1, Spectra_data.shape[1]).float()

model = Unet1D(
    dim = 64,
    dim_mults = (1, 2, 4, 8),
    channels = 1,
)

diffusion = GaussianDiffusion1D(
    model,
    seq_length=4000,
    timesteps = 1000,           # number of steps
    sampling_timesteps = 250    # number of sampling timesteps (using ddim for faster inference [see citation for ddim paper])
)

dataset = Dataset1D(torch.tensor(Spectra_data))

trainer = Trainer1D(
    diffusion,
    dataset=dataset,
    train_batch_size = 16,
    train_lr = 8e-5,
    train_num_steps = 20000000,         # total training steps
    gradient_accumulate_every = 2,    # gradient accumulation steps
    ema_decay = 0.995,                # exponential moving average decay
    amp = True,                       # turn on mixed precision
)

import os
folder_path = "results/"  # Path to the folder containing the files
largest_number = -1

for filename in os.listdir(folder_path):
    if filename.startswith("model-") and filename.endswith(".pt"):
        try:
            number = int(filename.split("-")[1].split(".")[0])
            largest_number = max(largest_number, number)
        except ValueError:
            pass  # Skip filenames that don't match the expected format
trainer.load(f'{largest_number}')
print(f'load {largest_number}')

trainer.train()