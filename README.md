# SA-GAN for Lunar DEM Reconstruction

This repository contains a Self-Attention Generative Adversarial Network (SA-GAN) designed for 3D Lunar surface reconstruction, transforming 60m/px DEM images into high-resolution 2m/px DEMs. 
<img width="882" height="483" alt="image" src="https://github.com/user-attachments/assets/4a3b8c38-454f-4398-b495-58f09eeda5d8" />

It has been optimized for high-performance training on multi-GPU nodes (such as A100s) using PyTorch's DistributedDataParallel (DDP), `torch.compile`, and shared-memory datasets.
<img width="844" height="471" alt="image" src="https://github.com/user-attachments/assets/0d447965-2523-4eb7-bbeb-003f39d465b6" />


## Directory Structure

- `src/`: Modular code containing Model structures (`Generator`, `Discriminator`), loss functions, Dataset wrappers, and utilities.
- `train.py`: Centralized multi-GPU training script with A100 optimizations.
- `inference.py`: Inference pipeline with 3D visualization comparisons.
- `scripts/`: Tools for downloading raw DTM/PDS datasets and preparing data patches.
- `notebooks/`: Exploratory Jupyter notebooks.
- `archive/`: Legacy monolithic training and evaluation scripts.

## Installation

Install the required dependencies via `pip`:

```bash
pip install -r requirements.txt
```

*(Ensure you have an environment configured with a CUDA-compatible version of PyTorch >= 2.0.0).*

## Usage

### Training

To begin multi-GPU training from scratch or resuming from the latest checkpoint, run:

```bash
python train.py --data_dir ./training_pairs --model_dir ./saved_models --batch_size 20 --epochs 300
```
Use `--compile` flag to enable `torch.compile` which increases performance on A100 architectures.
Check `python train.py --help` for available configurations.

### Inference & Visualization

To test the generator on a sample patch and generate a 3D side-by-side surface plot:

```bash
python inference.py --model ./saved_models/generator_best.pth --data_dir ./training_pairs
```
Check `python inference.py --help` for more 3D viewing angles and downsampling options.

## High-Performance Features
- Channels-last tensor formats for rapid convolutions.
- TF32 utilization for matrix multiplications on Ampere and newer GPUs.
- Fork-safe shared-memory preloading to bypass disk I/O bottlenecks during dataloading.
- Mixed Precision (bfloat16) to leverage large batch sizes while maintaining gradients stability.
