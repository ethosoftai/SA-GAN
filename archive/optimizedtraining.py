import os

import sys

import glob

import random

import numpy as np

import torch

import torch.nn as nn

import torch.optim as optim

from torch.utils.data import Dataset, DataLoader

import torch.distributed as dist

import torch.multiprocessing as mp

from torch.nn.parallel import DistributedDataParallel as DDP

from torch.utils.data.distributed import DistributedSampler

from torch.amp import autocast, GradScaler  # Yeni API

import warnings

from tqdm import tqdm



warnings.filterwarnings("ignore")



# ============================================================

# A100-SPECIFIC GLOBAL OPTIMIZATIONS

# ============================================================

torch.backends.cudnn.benchmark = True

torch.backends.cuda.matmul.allow_tf32 = True   # A100 TF32 tensor core

torch.backends.cudnn.allow_tf32 = True          # cuDNN TF32

torch.set_float32_matmul_precision('high')      # TF32 precision



# NCCL optimizasyonları

os.environ["NCCL_P2P_DISABLE"] = "0"

os.environ["NCCL_IB_DISABLE"] = "0"

os.environ["NCCL_TREE_THRESHOLD"] = "0"         # Tree allreduce her zaman açık

os.environ["NCCL_NSOCKS_PERTHREAD"] = "8"

os.environ["NCCL_SOCKET_NTHREADS"] = "4"

os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"



# --- AYARLAR ---

DATA_DIR = './training_pairs'

MODEL_DIR = './saved_models'

PATCH_SIZE = 512

BATCH_SIZE_PER_GPU = 20     # TF32+channels_last ile 80GB'a 20 sığar

NUM_WORKERS = 7             # 64 core / 8 GPU = 8 core/GPU, 7 worker + 1 main

EPOCHS = 300

LR = 2e-4

GRAD_ACCUM_STEPS = 2        # Effective batch = 20*8*2 = 320

SAMPLES_PER_IMAGE = 80      # Epoch başına görüntü başına crop sayısı





# ============================================================

# 1. DATASET — Shared Memory + Daha Hızlı Augmentation

# ============================================================

class LunarDataset(Dataset):

    def __init__(self, shared_inputs, shared_targets, n_samples, patch_size=512):

        """

        shared_inputs / shared_targets: list of np.ndarray (shared memory)

        """

        self.inputs = shared_inputs

        self.targets = shared_targets

        self.n_pairs = len(shared_inputs)

        self.n_samples = n_samples

        self.patch_size = patch_size



    def __len__(self):

        return self.n_samples



    def __getitem__(self, idx):

        i = idx % self.n_pairs  # Round-robin + random crop = yeterli çeşitlilik

        inp, tar = self.inputs[i], self.targets[i]



        h, w = inp.shape

        ps = self.patch_size

        y = random.randint(0, h - ps)

        x = random.randint(0, w - ps)



        # Contiguous copy — tensor dönüşümü daha hızlı

        inp_crop = np.ascontiguousarray(inp[y:y+ps, x:x+ps])

        tar_crop = np.ascontiguousarray(tar[y:y+ps, x:x+ps])



        # Random horizontal/vertical flip (in-place, CPU'da ucuz)

        if random.random() > 0.5:

            inp_crop = np.flip(inp_crop, axis=1).copy()

            tar_crop = np.flip(tar_crop, axis=1).copy()

        if random.random() > 0.5:

            inp_crop = np.flip(inp_crop, axis=0).copy()

            tar_crop = np.flip(tar_crop, axis=0).copy()



        return (torch.from_numpy(inp_crop).unsqueeze(0),

                torch.from_numpy(tar_crop).unsqueeze(0))





# ============================================================

# 2. MODEL — channels_last + torch.compile uyumlu

# ============================================================

class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),

            nn.InstanceNorm2d(channels),

            nn.LeakyReLU(0.2, True),

            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),

            nn.InstanceNorm2d(channels),

        )



    def forward(self, x):

        return x + self.block(x)





class Generator(nn.Module):

    def __init__(self):

        super().__init__()

        self.enc1 = nn.Sequential(

            nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2, True))

        self.enc2 = nn.Sequential(

            nn.Conv2d(64, 128, 4, 2, 1), nn.InstanceNorm2d(128), nn.LeakyReLU(0.2, True))

        self.enc3 = nn.Sequential(

            nn.Conv2d(128, 256, 4, 2, 1), nn.InstanceNorm2d(256), nn.LeakyReLU(0.2, True))

        self.bottleneck = nn.Sequential(*[ResidualBlock(256) for _ in range(8)])

        self.dec3 = nn.Sequential(

            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.InstanceNorm2d(128), nn.ReLU(True))

        self.dec2 = nn.Sequential(

            nn.ConvTranspose2d(256, 64, 4, 2, 1), nn.InstanceNorm2d(64), nn.ReLU(True))

        self.dec1 = nn.Sequential(

            nn.ConvTranspose2d(128, 1, 4, 2, 1), nn.Tanh())



    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(e1)

        e3 = self.enc3(e2)

        b = self.bottleneck(e3)

        d3 = self.dec3(b)

        d2 = self.dec2(torch.cat([d3, e2], 1))

        d1 = self.dec1(torch.cat([d2, e1], 1))

        return d1





class Discriminator(nn.Module):

    def __init__(self):

        super().__init__()



        def block(in_ch, out_ch, norm=True):

            layers = [nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1)]

            if norm:

                layers.append(nn.InstanceNorm2d(out_ch))

            layers.append(nn.LeakyReLU(0.2, True))

            return layers



        self.model = nn.Sequential(

            *block(2, 64, False), *block(64, 128),

            *block(128, 256), *block(256, 512),

            nn.Conv2d(512, 1, 3, 1, 1),

        )



    def forward(self, x, y):

        return self.model(torch.cat([x, y], 1))





class SlopeLoss(nn.Module):

    def forward(self, p, t):

        return (nn.functional.l1_loss(p[:, :, :, 1:] - p[:, :, :, :-1],

                                       t[:, :, :, 1:] - t[:, :, :, :-1]) +

                nn.functional.l1_loss(p[:, :, 1:, :] - p[:, :, :-1, :],

                                       t[:, :, 1:, :] - t[:, :, :-1, :]))





# ============================================================

# 3. TRAINING ENGINE

# ============================================================

def train_ddp(rank, world_size, shared_inputs, shared_targets, n_pairs):

    # --- DDP Init ---

    os.environ['MASTER_ADDR'] = '127.0.0.1'

    os.environ['MASTER_PORT'] = '29505'

    dist.init_process_group("nccl", rank=rank, world_size=world_size)

    torch.cuda.set_device(rank)



    # --- Dataset & Loader ---

    n_samples = n_pairs * SAMPLES_PER_IMAGE

    dataset = LunarDataset(shared_inputs, shared_targets, n_samples, PATCH_SIZE)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)

    dataloader = DataLoader(

        dataset,

        batch_size=BATCH_SIZE_PER_GPU,

        sampler=sampler,

        num_workers=NUM_WORKERS,

        pin_memory=True,

        drop_last=True,

        persistent_workers=True,

        prefetch_factor=3,          # Daha agresif prefetch

    )



    # --- Models → channels_last + compile ---

    gen = Generator().to(rank).to(memory_format=torch.channels_last)

    disc = Discriminator().to(rank).to(memory_format=torch.channels_last)



    # torch.compile — A100'da %15-30 hız artışı

    gen = torch.compile(gen, mode="reduce-overhead")

    disc = torch.compile(disc, mode="reduce-overhead")



    gen = DDP(gen, device_ids=[rank], find_unused_parameters=False,

              gradient_as_bucket_view=True, static_graph=True)

    disc = DDP(disc, device_ids=[rank], find_unused_parameters=False,

               gradient_as_bucket_view=True, static_graph=True)



    # --- Optimizers (fused Adam — CUDA kernel fusion) ---

    opt_G = optim.AdamW(gen.parameters(), lr=LR, betas=(0.5, 0.999),

                        weight_decay=0, fused=True)

    opt_D = optim.AdamW(disc.parameters(), lr=LR, betas=(0.5, 0.999),

                        weight_decay=0, fused=True)



    # --- Cosine LR Scheduler ---

    sched_G = optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=EPOCHS, eta_min=1e-6)

    sched_D = optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=EPOCHS, eta_min=1e-6)



    # --- Losses ---

    criterion_GAN = nn.MSELoss()

    criterion_L1 = nn.L1Loss()

    criterion_Slope = SlopeLoss()



    # bf16 scaler — A100 bf16 desteği mükemmel, fp16'dan daha kararlı

    scaler_G = GradScaler("cuda")

    scaler_D = GradScaler("cuda")



    best_g_loss = float('inf')

    os.makedirs(MODEL_DIR, exist_ok=True)



    # Label cache — her batch'te yeniden allocate etmemek için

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

        print(f"  8x A100 OPTIMIZED TRAINING")

        print(f"  Batch/GPU: {BATCH_SIZE_PER_GPU} | Effective: {BATCH_SIZE_PER_GPU * world_size * GRAD_ACCUM_STEPS}")

        print(f"  TF32: ON | channels_last: ON | torch.compile: ON")

        print(f"  Fused AdamW | Cosine LR | BF16 AMP | Gradient Accum: {GRAD_ACCUM_STEPS}")

        print(f"  Workers/GPU: {NUM_WORKERS} | Prefetch: 3")

        print(f"{'='*60}\n")



    for epoch in range(EPOCHS):

        sampler.set_epoch(epoch)

        gen.train()

        disc.train()

        epoch_g_loss = 0.0

        epoch_d_loss = 0.0



        loader = dataloader

        if rank == 0:

            loader = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}", ncols=100)



        for i, (real_A, real_B) in enumerate(loader):

            # channels_last formatına çevir + GPU'ya taşı

            real_A = real_A.to(rank, non_blocking=True, memory_format=torch.channels_last)

            real_B = real_B.to(rank, non_blocking=True, memory_format=torch.channels_last)



            # =========== DISCRIMINATOR ===========

            with autocast("cuda", dtype=torch.bfloat16):

                fake_B = gen(real_A)



                # Tek forward pass — eskiden 4 kere disc çağrılıyordu, şimdi 2

                pred_real = disc(real_A, real_B)

                pred_fake = disc(real_A, fake_B.detach())



                loss_D = 0.5 * (

                    criterion_GAN(pred_real, get_labels(pred_real, 1)) +

                    criterion_GAN(pred_fake, get_labels(pred_fake, 0))

                )

                loss_D = loss_D / GRAD_ACCUM_STEPS



            scaler_D.scale(loss_D).backward()



            if (i + 1) % GRAD_ACCUM_STEPS == 0:

                scaler_D.unscale_(opt_D)

                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)

                scaler_D.step(opt_D)

                scaler_D.update()

                opt_D.zero_grad(set_to_none=True)



            # =========== GENERATOR ===========

            with autocast("cuda", dtype=torch.bfloat16):

                pred_fake_for_G = disc(real_A, fake_B)

                loss_G = (criterion_GAN(pred_fake_for_G, get_labels(pred_fake_for_G, 1))

                          + 100.0 * criterion_L1(fake_B, real_B)

                          + 50.0 * criterion_Slope(fake_B, real_B))

                loss_G = loss_G / GRAD_ACCUM_STEPS



            scaler_G.scale(loss_G).backward()



            if (i + 1) % GRAD_ACCUM_STEPS == 0:

                scaler_G.unscale_(opt_G)

                torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)

                scaler_G.step(opt_G)

                scaler_G.update()

                opt_G.zero_grad(set_to_none=True)



            epoch_g_loss += loss_G.item() * GRAD_ACCUM_STEPS

            epoch_d_loss += loss_D.item() * GRAD_ACCUM_STEPS



            if rank == 0 and isinstance(loader, tqdm):

                loader.set_postfix(D=f"{loss_D.item()*GRAD_ACCUM_STEPS:.3f}",

                                   G=f"{loss_G.item()*GRAD_ACCUM_STEPS:.3f}")



        # --- Epoch Sonu ---

        sched_G.step()

        sched_D.step()



        if rank == 0:

            avg_g = epoch_g_loss / len(dataloader)

            avg_d = epoch_d_loss / len(dataloader)

            lr_now = sched_G.get_last_lr()[0]

            print(f"[Epoch {epoch+1}] G_avg: {avg_g:.4f} | D_avg: {avg_d:.4f} | LR: {lr_now:.6f}")



            # Her 10 epoch'ta checkpoint

            if (epoch + 1) % 10 == 0:

                torch.save({

                    'epoch': epoch + 1,

                    'gen': gen.module._orig_mod.state_dict(),  # compile uyumlu

                    'disc': disc.module._orig_mod.state_dict(),

                    'opt_G': opt_G.state_dict(),

                    'opt_D': opt_D.state_dict(),

                    'sched_G': sched_G.state_dict(),

                    'sched_D': sched_D.state_dict(),

                    'best_g_loss': best_g_loss,

                }, os.path.join(MODEL_DIR, f"checkpoint_e{epoch+1}.pth"))



            if avg_g < best_g_loss:

                best_g_loss = avg_g

                torch.save(gen.module._orig_mod.state_dict(),

                           os.path.join(MODEL_DIR, "generator_best.pth"))

                print(f"  ⭐ Best model saved: {best_g_loss:.4f}")



    dist.destroy_process_group()





# ============================================================

# 4. DATA PRE-LOADER — fork-safe shared memory

# ============================================================

def preload_to_shared_memory():

    """

    RAM'e yükle + numpy arrayları shared memory'ye kopyala.

    mp.spawn fork kullandığı için normal numpy arraylar kopyalanır,

    shared memory versiyonu tüm worker'lar arasında paylaşılır → RAM tasarrufu.

    """

    files = sorted(glob.glob(os.path.join(DATA_DIR, '*.npz')))

    print(f"[*] {len(files)} dosya shared memory'ye yükleniyor (640GB RAM)...")



    shared_inputs = []

    shared_targets = []



    for f in tqdm(files, desc="Loading to RAM"):

        try:

            data = np.load(f)

            inp = data['input'].astype(np.float32)

            tar = data['target'].astype(np.float32)



            # Shared memory tensor oluştur → fork sonrası kopyalanmaz

            inp_shared = torch.from_numpy(inp).share_memory_().numpy()

            tar_shared = torch.from_numpy(tar).share_memory_().numpy()



            shared_inputs.append(inp_shared)

            shared_targets.append(tar_shared)

        except Exception as e:

            print(f"  [!] Skip {f}: {e}")

            continue



    print(f"[+] {len(shared_inputs)} çift shared memory'de hazır.")

    return shared_inputs, shared_targets





# ============================================================

# 5. MAIN

# ============================================================

if __name__ == "__main__":

    mp.set_start_method('spawn', force=True)  # CUDA + multiprocessing güvenliği



    world_size = torch.cuda.device_count()

    assert world_size >= 1, "GPU bulunamadı!"



    os.makedirs(MODEL_DIR, exist_ok=True)



    # Veriyi shared memory'ye yükle

    shared_inputs, shared_targets = preload_to_shared_memory()

    n_pairs = len(shared_inputs)



    print(f"\n[*] {world_size}x A100 ile eğitim başlıyor...")

    print(f"    Effective batch size: {BATCH_SIZE_PER_GPU * world_size * GRAD_ACCUM_STEPS}")

    print(f"    Samples/epoch: {n_pairs * SAMPLES_PER_IMAGE}\n")



    mp.spawn(

        train_ddp,

        args=(world_size, shared_inputs, shared_targets, n_pairs),

        nprocs=world_size,

        join=True,

    )

