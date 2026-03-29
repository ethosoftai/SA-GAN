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

from torch.cuda.amp import autocast, GradScaler

import warnings

from tqdm import tqdm



warnings.filterwarnings("ignore")

torch.backends.cudnn.benchmark = True # A100 için hayati



# --- AYARLAR ---

DATA_DIR = './training_pairs'

MODEL_DIR = './saved_models'

PATCH_SIZE = 512

BATCH_SIZE_PER_GPU = 12 # 80GB VRAM olduğu için 8'den 12'ye çıkardık

NUM_WORKERS = 8         # GPU başına worker

EPOCHS = 300

LR = 2e-4



# GPU'lar arası gradyan senkronizasyonunu hızlandırır

os.environ["NCCL_P2P_DISABLE"] = "0" 



# --- 1. OPTİMİZE DATASET (RAM PRE-LOADING) ---

class LunarDataset(Dataset):

    def __init__(self, preloaded_data, patch_size=512):

        self.data = preloaded_data # Artık diskten değil RAM'den okuyacak

        self.patch_size = patch_size



    def __len__(self):

        return len(self.data) * 60 # Örnekleme sayısını hafif artırdık



    def __getitem__(self, idx):

        # RAM'deki listeden rastgele bir matris seç

        inp, tar = random.choice(self.data)

        

        h, w = inp.shape

        # Rastgele Crop

        y = random.randint(0, h - self.patch_size)

        x = random.randint(0, w - self.patch_size)

        

        # Copy yaparak hafıza sızıntısını engelle

        inp_crop = inp[y:y+self.patch_size, x:x+self.patch_size].copy()

        tar_crop = tar[y:y+self.patch_size, x:x+self.patch_size].copy()

        

        return torch.from_numpy(inp_crop).unsqueeze(0), torch.from_numpy(tar_crop).unsqueeze(0)



# --- 2. MODELLER (Aynı kalıyor, performans için optimize) ---

class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),

            nn.InstanceNorm2d(channels), nn.LeakyReLU(0.2, True),

            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),

            nn.InstanceNorm2d(channels)

        )

    def forward(self, x): return x + self.block(x)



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

        e1 = self.enc1(x); e2 = self.enc2(e1); e3 = self.enc3(e2)

        b = self.bottleneck(e3); d3 = self.dec3(b)

        d2 = self.dec2(torch.cat([d3, e2], 1))

        d1 = self.dec1(torch.cat([d2, e1], 1))

        return d1



class Discriminator(nn.Module):

    def __init__(self):

        super().__init__()

        def block(in_ch, out_ch, norm=True):

            layers = [nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1)]

            if norm: layers.append(nn.InstanceNorm2d(out_ch))

            layers.append(nn.LeakyReLU(0.2, True))

            return layers

        self.model = nn.Sequential(*block(2, 64, False), *block(64, 128), *block(128, 256), *block(256, 512), nn.Conv2d(512, 1, 3, 1, 1))

    def forward(self, x, y): return self.model(torch.cat([x, y], 1))



class SlopeLoss(nn.Module):

    def forward(self, p, t):

        return nn.L1Loss()(p[:,:,:,1:]-p[:,:,:,:-1], t[:,:,:,1:]-t[:,:,:,:-1]) + \

               nn.L1Loss()(p[:,:,1:,:]-p[:,:,:-1,:], t[:,:,1:,:]-t[:,:,:-1,:])



# --- 3. EĞİTİM MOTORU ---

def train_ddp(rank, world_size, preloaded_data):

    os.environ['MASTER_ADDR'] = '127.0.0.1'

    os.environ['MASTER_PORT'] = '29505'

    dist.init_process_group("nccl", rank=rank, world_size=world_size)

    torch.cuda.set_device(rank)



    dataset = LunarDataset(preloaded_data, PATCH_SIZE)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE_PER_GPU, sampler=sampler, 

                            num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,

                            persistent_workers=True, prefetch_factor=2)



    gen = DDP(Generator().to(rank), device_ids=[rank], find_unused_parameters=False)

    disc = DDP(Discriminator().to(rank), device_ids=[rank], find_unused_parameters=False)



    opt_G = optim.Adam(gen.parameters(), lr=LR, betas=(0.5, 0.999))

    opt_D = optim.Adam(disc.parameters(), lr=LR, betas=(0.5, 0.999))

    

    criterion_GAN, criterion_L1, criterion_Slope = nn.MSELoss().to(rank), nn.L1Loss().to(rank), SlopeLoss().to(rank)

    scaler_G, scaler_D = GradScaler(), GradScaler()

    

    best_g_loss = float('inf')



    if rank == 0: print(f"[*] 🚀 Eğitim 8x A100 üzerinde kükrüyor! RAM-Cache devrede.")



    for epoch in range(EPOCHS):

        sampler.set_epoch(epoch)

        epoch_g_loss = 0.0

        

        for i, (real_A, real_B) in enumerate(dataloader):

            real_A, real_B = real_A.to(rank, non_blocking=True), real_B.to(rank, non_blocking=True)

            

            # --- Discriminator ---

            opt_D.zero_grad(set_to_none=True)

            with autocast():

                fake_B = gen(real_A)

                loss_D = (criterion_GAN(disc(real_A, real_B), torch.ones_like(disc(real_A, real_B))) + \

                          criterion_GAN(disc(real_A, fake_B.detach()), torch.zeros_like(disc(real_A, fake_B.detach())))) * 0.5

            scaler_D.scale(loss_D).backward(); scaler_D.step(opt_D); scaler_D.update()

            

            # --- Generator ---

            opt_G.zero_grad(set_to_none=True)

            with autocast():

                loss_G = criterion_GAN(disc(real_A, fake_B), torch.ones_like(disc(real_A, fake_B))) + \

                         100.0 * criterion_L1(fake_B, real_B) + 50.0 * criterion_Slope(fake_B, real_B)

            scaler_G.scale(loss_G).backward(); scaler_G.step(opt_G); scaler_G.update()

            

            epoch_g_loss += loss_G.item()

            if rank == 0 and i % 50 == 0:

                print(f"[E {epoch+1}] [B {i}/{len(dataloader)}] D:{loss_D.item():.4f} G:{loss_G.item():.4f}")



        if rank == 0:

            avg_loss = epoch_g_loss / len(dataloader)

            if avg_loss < best_g_loss:

                best_g_loss = avg_loss

                torch.save(gen.module.state_dict(), os.path.join(MODEL_DIR, "generator_best.pth"))

                print(f"⭐ Best Model Saved: {best_g_loss:.4f}")



    dist.destroy_process_group()



# --- 4. DATA PRE-LOADER (1 TB RAM Avantajı) ---

def preload_to_ram():

    files = glob.glob(os.path.join(DATA_DIR, '*.npz'))

    print(f"[*] 1 TB RAM'in gücü adına! {len(files)} dosya RAM'e yükleniyor...")

    preloaded = []

    for f in tqdm(files):

        try:

            data = np.load(f)

            # Sadece eğitimde işimize yarayacak float32 matrisleri RAM'e alıyoruz

            preloaded.append((data['input'].astype(np.float32), data['target'].astype(np.float32)))

        except: continue

    print(f"[+] Yükleme tamam. RAM'de {len(preloaded)} temiz çift hazır.")

    return preloaded



if __name__ == "__main__":

    world_size = torch.cuda.device_count()

    # 1. Adım: Veriyi RAM'e yükle (Tüm GPU süreçleri bu nesneyi paylaşacak)

    data_in_ram = preload_to_ram()

    

    print(f"[*] Multi-GPU Başlatılıyor ({world_size} A100)...")

    mp.spawn(train_ddp, args=(world_size, data_in_ram), nprocs=world_size, join=True)
