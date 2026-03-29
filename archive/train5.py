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

from torch.amp import autocast, GradScaler

import warnings

from tqdm import tqdm

import time



warnings.filterwarnings("ignore")



# ============================================================

# A100 GLOBAL OPTIMIZATIONS

# ============================================================

torch.backends.cudnn.benchmark = True

torch.backends.cuda.matmul.allow_tf32 = True

torch.backends.cudnn.allow_tf32 = True

torch.set_float32_matmul_precision('high')



os.environ["NCCL_P2P_DISABLE"] = "0"

os.environ["NCCL_IB_DISABLE"] = "0"

os.environ["NCCL_TREE_THRESHOLD"] = "0"

os.environ["NCCL_NSOCKS_PERTHREAD"] = "8"

os.environ["NCCL_SOCKET_NTHREADS"] = "4"

os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"



# --- AYARLAR ---

DATA_DIR = './training_pairs'

MODEL_DIR = './saved_models'

CACHE_DIR = '/dev/shm/lunar_cache'  # tmpfs RAM disk — disk I/O sıfır

PATCH_SIZE = 512

BATCH_SIZE_PER_GPU = 20

NUM_WORKERS = 7

EPOCHS = 300

LR = 2e-4

GRAD_ACCUM_STEPS = 2

SAMPLES_PER_IMAGE = 80





# ============================================================

# 1. DATASET — Memory-Mapped Files (fork/spawn safe)

# ============================================================

class LunarDataset(Dataset):

    """

    Her worker kendi mmap handle'ını açar — pickle sorunu yok,

    RAM paylaşımı OS-level'da otomatik.

    """

    def __init__(self, cache_dir, n_pairs, n_samples, patch_size=512):

        self.cache_dir = cache_dir

        self.n_pairs = n_pairs

        self.n_samples = n_samples

        self.patch_size = patch_size

        self._mmaps = None  # Lazy init — worker'da açılacak



    def _ensure_mmaps(self):

        if self._mmaps is None:

            self._mmaps = []

            for i in range(self.n_pairs):

                inp = np.load(os.path.join(self.cache_dir, f"inp_{i}.npy"), mmap_mode='r')

                tar = np.load(os.path.join(self.cache_dir, f"tar_{i}.npy"), mmap_mode='r')

                self._mmaps.append((inp, tar))



    def __len__(self):

        return self.n_samples



    def __getitem__(self, idx):

        self._ensure_mmaps()



        i = idx % self.n_pairs

        inp, tar = self._mmaps[i]



        h, w = inp.shape

        ps = self.patch_size

        y = random.randint(0, h - ps)

        x = random.randint(0, w - ps)



        inp_crop = np.array(inp[y:y+ps, x:x+ps], dtype=np.float32)

        tar_crop = np.array(tar[y:y+ps, x:x+ps], dtype=np.float32)



        # Random flip augmentation

        if random.random() > 0.5:

            inp_crop = np.ascontiguousarray(inp_crop[:, ::-1])

            tar_crop = np.ascontiguousarray(tar_crop[:, ::-1])

        if random.random() > 0.5:

            inp_crop = np.ascontiguousarray(inp_crop[::-1, :])

            tar_crop = np.ascontiguousarray(tar_crop[::-1, :])



        return (torch.from_numpy(inp_crop).unsqueeze(0),

                torch.from_numpy(tar_crop).unsqueeze(0))





# ============================================================

# 2. MODEL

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

        self.enc1 = nn.Sequential(nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2, True))

        self.enc2 = nn.Sequential(nn.Conv2d(64, 128, 4, 2, 1), nn.InstanceNorm2d(128), nn.LeakyReLU(0.2, True))

        self.enc3 = nn.Sequential(nn.Conv2d(128, 256, 4, 2, 1), nn.InstanceNorm2d(256), nn.LeakyReLU(0.2, True))

        self.bottleneck = nn.Sequential(*[ResidualBlock(256) for _ in range(8)])

        self.dec3 = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.InstanceNorm2d(128), nn.ReLU(True))

        self.dec2 = nn.Sequential(nn.ConvTranspose2d(256, 64, 4, 2, 1), nn.InstanceNorm2d(64), nn.ReLU(True))

        self.dec1 = nn.Sequential(nn.ConvTranspose2d(128, 1, 4, 2, 1), nn.Tanh())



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

def train_ddp(rank, world_size, n_pairs):

    os.environ['MASTER_ADDR'] = '127.0.0.1'

    os.environ['MASTER_PORT'] = '29505'

    dist.init_process_group("nccl", rank=rank, world_size=world_size)

    torch.cuda.set_device(rank)



    # --- Dataset & Loader ---

    n_samples = n_pairs * SAMPLES_PER_IMAGE

    dataset = LunarDataset(CACHE_DIR, n_pairs, n_samples, PATCH_SIZE)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)

    dataloader = DataLoader(

        dataset,

        batch_size=BATCH_SIZE_PER_GPU,

        sampler=sampler,

        num_workers=NUM_WORKERS,

        pin_memory=True,

        drop_last=True,

        persistent_workers=True,

        prefetch_factor=3,

    )



    # --- Models → channels_last ---

    gen = Generator().to(rank).to(memory_format=torch.channels_last)

    disc = Discriminator().to(rank).to(memory_format=torch.channels_last)



    gen = DDP(gen, device_ids=[rank], find_unused_parameters=False,

              gradient_as_bucket_view=True, static_graph=True)

    disc = DDP(disc, device_ids=[rank], find_unused_parameters=False,

               gradient_as_bucket_view=True, static_graph=True)



    # --- Fused AdamW ---

    opt_G = optim.AdamW(gen.parameters(), lr=LR, betas=(0.5, 0.999),

                        weight_decay=0, fused=True)

    opt_D = optim.AdamW(disc.parameters(), lr=LR, betas=(0.5, 0.999),

                        weight_decay=0, fused=True)



    sched_G = optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=EPOCHS, eta_min=1e-6)

    sched_D = optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=EPOCHS, eta_min=1e-6)



    criterion_GAN = nn.MSELoss()

    criterion_L1 = nn.L1Loss()

    criterion_Slope = SlopeLoss()



    scaler_G = GradScaler("cuda")

    scaler_D = GradScaler("cuda")



    best_g_loss = float('inf')

    start_epoch = 0

    os.makedirs(MODEL_DIR, exist_ok=True)



    # =========== CHECKPOINT RESUME ===========

    # En son checkpoint'u otomatik bul

    ckpt_files = sorted(glob.glob(os.path.join(MODEL_DIR, "checkpoint_e*.pth")))

    if ckpt_files:

        latest_ckpt = ckpt_files[-1]  # En yüksek epoch numaralı

        if rank == 0:

            print(f"[*] Checkpoint bulundu: {latest_ckpt}")

        ckpt = torch.load(latest_ckpt, map_location=f"cuda:{rank}", weights_only=False)



        gen.module.load_state_dict(ckpt['gen'])

        disc.module.load_state_dict(ckpt['disc'])

        opt_G.load_state_dict(ckpt['opt_G'])

        opt_D.load_state_dict(ckpt['opt_D'])

        sched_G.load_state_dict(ckpt['sched_G'])

        sched_D.load_state_dict(ckpt['sched_D'])

        start_epoch = ckpt['epoch']

        best_g_loss = ckpt.get('best_g_loss', float('inf'))



        if rank == 0:

            print(f"[+] Epoch {start_epoch}'dan devam ediliyor (best_g: {best_g_loss:.4f})")

        del ckpt

        torch.cuda.empty_cache()

    else:

        if rank == 0:

            print("[*] Checkpoint bulunamadı, sıfırdan başlanıyor.")



    # Label cache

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

        print(f"  8x A100 TRAINING — RESUME from epoch {start_epoch}")

        print(f"  Batch/GPU: {BATCH_SIZE_PER_GPU} | Effective: {BATCH_SIZE_PER_GPU * world_size * GRAD_ACCUM_STEPS}")

        print(f"  TF32: ON | channels_last: ON")

        print(f"  Fused AdamW | Cosine LR | BF16 AMP | Grad Accum: {GRAD_ACCUM_STEPS}")

        print(f"  Workers/GPU: {NUM_WORKERS} | Prefetch: 3")

        print(f"  Data pairs: {n_pairs} | Samples/epoch: {n_pairs * SAMPLES_PER_IMAGE}")

        print(f"  Remaining epochs: {EPOCHS - start_epoch}")

        print(f"{'='*60}\n")



    for epoch in range(start_epoch, EPOCHS):

        sampler.set_epoch(epoch)

        gen.train()

        disc.train()

        epoch_g_loss = 0.0

        epoch_d_loss = 0.0

        t0 = time.time()



        opt_G.zero_grad(set_to_none=True)

        opt_D.zero_grad(set_to_none=True)



        loader = dataloader

        if rank == 0:

            loader = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}", ncols=100)



        for i, (real_A, real_B) in enumerate(loader):

            real_A = real_A.to(rank, non_blocking=True, memory_format=torch.channels_last)

            real_B = real_B.to(rank, non_blocking=True, memory_format=torch.channels_last)



            # =========== DISCRIMINATOR ===========

            with autocast("cuda", dtype=torch.bfloat16):

                fake_B = gen(real_A)

                pred_real = disc(real_A, real_B)

                pred_fake = disc(real_A, fake_B.detach())

                loss_D = 0.5 * (

                    criterion_GAN(pred_real, get_labels(pred_real, 1)) +

                    criterion_GAN(pred_fake, get_labels(pred_fake, 0))

                ) / GRAD_ACCUM_STEPS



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

                loss_G = (

                    criterion_GAN(pred_fake_for_G, get_labels(pred_fake_for_G, 1))

                    + 100.0 * criterion_L1(fake_B, real_B)

                    + 50.0 * criterion_Slope(fake_B, real_B)

                ) / GRAD_ACCUM_STEPS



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



        # --- Epoch End ---

        sched_G.step()

        sched_D.step()



        if rank == 0:

            elapsed = time.time() - t0

            avg_g = epoch_g_loss / len(dataloader)

            avg_d = epoch_d_loss / len(dataloader)

            lr_now = sched_G.get_last_lr()[0]

            print(f"[Epoch {epoch+1}] G: {avg_g:.4f} | D: {avg_d:.4f} | "

                  f"LR: {lr_now:.6f} | Time: {elapsed:.1f}s")



            if (epoch + 1) % 5 == 0:

                ckpt_data = {

                    'epoch': epoch + 1,

                    'gen': gen.module.state_dict(),

                    'disc': disc.module.state_dict(),

                    'opt_G': opt_G.state_dict(),

                    'opt_D': opt_D.state_dict(),

                    'sched_G': sched_G.state_dict(),

                    'sched_D': sched_D.state_dict(),

                    'best_g_loss': best_g_loss,

                }

                torch.save(ckpt_data, os.path.join(MODEL_DIR, f"checkpoint_e{epoch+1}.pth"))

                # Her zaman güncel "latest" checkpoint

                torch.save(ckpt_data, os.path.join(MODEL_DIR, "checkpoint_latest.pth"))

                print(f"  💾 Checkpoint saved: epoch {epoch+1}")



            if avg_g < best_g_loss:

                best_g_loss = avg_g

                torch.save(gen.module.state_dict(),

                           os.path.join(MODEL_DIR, "generator_best.pth"))

                print(f"  ⭐ Best model saved: {best_g_loss:.4f}")



    dist.destroy_process_group()





# ============================================================

# 4. NPZ → MMAP CACHE (bir kez çalışır, sonra atlanır)

# ============================================================

def prepare_mmap_cache():

    """

    npz → npy cache. /dev/shm (RAM disk) kullanır, yoksa ./ram_cache'e fallback.

    count tabanlı index — skip edilen dosyalar boşluk bırakmaz.

    """

    global CACHE_DIR

    if not os.path.isdir('/dev/shm') or not os.access('/dev/shm', os.W_OK):

        CACHE_DIR = './ram_cache'

        print("[!] /dev/shm yok, ./ram_cache kullanılıyor.")



    os.makedirs(CACHE_DIR, exist_ok=True)

    files = sorted(glob.glob(os.path.join(DATA_DIR, '*.npz')))

    if not files:

        raise FileNotFoundError(f"Hiç npz bulunamadı: {DATA_DIR}")



    # Cache zaten tamam mı? — count dosyasına bak

    count_file = os.path.join(CACHE_DIR, "n_pairs.txt")

    if os.path.exists(count_file):

        n = int(open(count_file).read().strip())

        # Spot check: son dosya var mı?

        if os.path.exists(os.path.join(CACHE_DIR, f"inp_{n-1}.npy")):

            print(f"[*] Cache zaten mevcut ({n} çift). Atlanıyor.")

            return n



    print(f"[*] {len(files)} npz → npy ({CACHE_DIR})")

    count = 0

    total_mb = 0

    for file_idx, f in enumerate(files):

        t0 = time.time()

        try:

            data = np.load(f)

            inp = data['input'].astype(np.float32)

            tar = data['target'].astype(np.float32)



            # Boyut kontrolü — patch kesilemeyecek kadar küçükse atla

            if inp.shape[0] < PATCH_SIZE or inp.shape[1] < PATCH_SIZE:

                print(f"  [!] SKIP (too small {inp.shape}): {os.path.basename(f)}")

                continue



            # count tabanlı index → boşluk yok

            np.save(os.path.join(CACHE_DIR, f"inp_{count}.npy"), inp)

            np.save(os.path.join(CACHE_DIR, f"tar_{count}.npy"), tar)



            mb = (inp.nbytes + tar.nbytes) / 1e6

            total_mb += mb

            elapsed = time.time() - t0

            print(f"  [{file_idx+1}/{len(files)}] {os.path.basename(f)} → "

                  f"{inp.shape} | {mb:.0f}MB | {elapsed:.1f}s → idx {count}")

            count += 1

        except Exception as e:

            print(f"  [!] SKIP {os.path.basename(f)}: {e}")



    # Kaç çift olduğunu kaydet

    with open(count_file, 'w') as fh:

        fh.write(str(count))



    print(f"[+] Cache hazır: {count} çift, toplam {total_mb/1000:.1f}GB")

    return count





# ============================================================

# 5. MAIN

# ============================================================

if __name__ == "__main__":

    mp.set_start_method('spawn', force=True)



    world_size = torch.cuda.device_count()

    assert world_size >= 1, "GPU bulunamadı!"

    os.makedirs(MODEL_DIR, exist_ok=True)



    # npz → npy cache (ilk çalıştırmada bir kez)

    n_pairs = prepare_mmap_cache()



    print(f"\n[*] {world_size}x A100 ile eğitim başlıyor...")

    print(f"    Effective batch size: {BATCH_SIZE_PER_GPU * world_size * GRAD_ACCUM_STEPS}")

    print(f"    Samples/epoch: {n_pairs * SAMPLES_PER_IMAGE}\n")



    mp.spawn(

        train_ddp,

        args=(world_size, n_pairs),

        nprocs=world_size,

        join=True,

    )
