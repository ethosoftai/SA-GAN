import os
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from src.models import Generator, Discriminator, SlopeLoss
from src.data import LunarDataset, preload_to_shared_memory
from src.utils import setup_a100_optimizations, setup_ddp, cleanup_ddp

import warnings
warnings.filterwarnings("ignore")

def train_ddp(rank, world_size, shared_inputs, shared_targets, n_pairs, args):
    setup_ddp(rank, world_size)
    setup_a100_optimizations()

    n_samples = n_pairs * args.samples_per_image
    dataset = LunarDataset(shared_inputs, shared_targets, n_samples, args.patch_size)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        prefetch_factor=3,
    )

    gen = Generator().to(rank).to(memory_format=torch.channels_last)
    disc = Discriminator().to(rank).to(memory_format=torch.channels_last)

    if args.compile:
        gen = torch.compile(gen, mode="reduce-overhead")
        disc = torch.compile(disc, mode="reduce-overhead")

    gen = DDP(gen, device_ids=[rank], find_unused_parameters=False, gradient_as_bucket_view=True, static_graph=True)
    disc = DDP(disc, device_ids=[rank], find_unused_parameters=False, gradient_as_bucket_view=True, static_graph=True)

    opt_G = optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.5, 0.999), weight_decay=0, fused=True)
    opt_D = optim.AdamW(disc.parameters(), lr=args.lr, betas=(0.5, 0.999), weight_decay=0, fused=True)

    sched_G = optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=args.epochs, eta_min=1e-6)
    sched_D = optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=args.epochs, eta_min=1e-6)

    criterion_GAN = nn.MSELoss()
    criterion_L1 = nn.L1Loss()
    criterion_Slope = SlopeLoss()

    scaler_G = GradScaler("cuda")
    scaler_D = GradScaler("cuda")

    best_g_loss = float('inf')
    os.makedirs(args.model_dir, exist_ok=True)

    ones_cache = {}
    zeros_cache = {}

    def get_labels(pred, value):
        cache = ones_cache if value == 1 else zeros_cache
        key = pred.shape
        if key not in cache:
            cache[key] = torch.full_like(pred, value)
        return cache[key]

    if rank == 0:
        print(f"\n{'='*60}")
        print(f"  SA-GAN Distributed Training")
        print(f"  Effective batch size: {args.batch_size * world_size * args.grad_accum}")
        print(f"{'='*60}\n")

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        gen.train()
        disc.train()
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0

        loader = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}", ncols=100) if rank == 0 else dataloader

        for i, (real_A, real_B) in enumerate(loader):
            real_A = real_A.to(rank, non_blocking=True, memory_format=torch.channels_last)
            real_B = real_B.to(rank, non_blocking=True, memory_format=torch.channels_last)

            # DISCRIMINATOR
            with autocast("cuda", dtype=torch.bfloat16):
                fake_B = gen(real_A)
                pred_real = disc(real_A, real_B)
                pred_fake = disc(real_A, fake_B.detach())
                loss_D = 0.5 * (
                    criterion_GAN(pred_real, get_labels(pred_real, 1)) +
                    criterion_GAN(pred_fake, get_labels(pred_fake, 0))
                ) / args.grad_accum

            scaler_D.scale(loss_D).backward()

            if (i + 1) % args.grad_accum == 0:
                scaler_D.unscale_(opt_D)
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                scaler_D.step(opt_D)
                scaler_D.update()
                opt_D.zero_grad(set_to_none=True)

            # GENERATOR
            with autocast("cuda", dtype=torch.bfloat16):
                pred_fake_for_G = disc(real_A, fake_B)
                loss_G = (criterion_GAN(pred_fake_for_G, get_labels(pred_fake_for_G, 1))
                          + 100.0 * criterion_L1(fake_B, real_B)
                          + 50.0 * criterion_Slope(fake_B, real_B)) / args.grad_accum

            scaler_G.scale(loss_G).backward()

            if (i + 1) % args.grad_accum == 0:
                scaler_G.unscale_(opt_G)
                torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
                scaler_G.step(opt_G)
                scaler_G.update()
                opt_G.zero_grad(set_to_none=True)

            epoch_g_loss += loss_G.item() * args.grad_accum
            epoch_d_loss += loss_D.item() * args.grad_accum

            if rank == 0 and isinstance(loader, tqdm):
                loader.set_postfix(D=f"{loss_D.item()*args.grad_accum:.3f}", G=f"{loss_G.item()*args.grad_accum:.3f}")

        sched_G.step()
        sched_D.step()

        if rank == 0:
            avg_g = epoch_g_loss / len(dataloader)
            avg_d = epoch_d_loss / len(dataloader)
            lr_now = sched_G.get_last_lr()[0]
            print(f"[Epoch {epoch+1}] G_avg: {avg_g:.4f} | D_avg: {avg_d:.4f} | LR: {lr_now:.6f}")

            if (epoch + 1) % args.save_every == 0:
                state_dict_g = gen.module._orig_mod.state_dict() if args.compile else gen.module.state_dict()
                state_dict_d = disc.module._orig_mod.state_dict() if args.compile else disc.module.state_dict()
                torch.save({
                    'epoch': epoch + 1,
                    'gen': state_dict_g,
                    'disc': state_dict_d,
                    'opt_G': opt_G.state_dict(),
                    'opt_D': opt_D.state_dict(),
                    'sched_G': sched_G.state_dict(),
                    'sched_D': sched_D.state_dict(),
                    'best_g_loss': best_g_loss,
                }, os.path.join(args.model_dir, f"checkpoint_e{epoch+1}.pth"))

            if avg_g < best_g_loss:
                best_g_loss = avg_g
                state_dict_g = gen.module._orig_mod.state_dict() if args.compile else gen.module.state_dict()
                torch.save(state_dict_g, os.path.join(args.model_dir, "generator_best.pth"))
                print(f"  ⭐ Best model saved: {best_g_loss:.4f}")

    cleanup_ddp()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./training_pairs")
    parser.add_argument("--model_dir", type=str, default="./saved_models")
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--samples_per_image", type=int, default=80)
    parser.add_argument("--patch_size", type=int, default=512)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--compile", action="store_true", help="Use torch.compile to optimize the model")
    args = parser.parse_args()

    mp.set_start_method('spawn', force=True)
    world_size = torch.cuda.device_count()
    assert world_size >= 1, "GPU not found!"

    os.makedirs(args.model_dir, exist_ok=True)
    shared_inputs, shared_targets = preload_to_shared_memory(args.data_dir)
    n_pairs = len(shared_inputs)

    print(f"\n[*] Starting training with {world_size} GPUs")
    mp.spawn(
        train_ddp,
        args=(world_size, shared_inputs, shared_targets, n_pairs, args),
        nprocs=world_size,
        join=True,
    )
