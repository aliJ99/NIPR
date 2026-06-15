#!/usr/bin/env python
# coding: utf-8
import logging
import time

import numpy as np
import pandas as pd 
import torch
import torch.optim as optim

from param import *

from drunet_architecture import UNetRes
from dataset import CustomDataset
from misc import Timer, create_folder
from Transformations import AddNoise



import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import StepLR
import torch.nn.parallel
from datetime import date,datetime
import os
import random

from pretrained_drunet import import_pretrained_drunet, DRUNet


def pytorch_to_numpy(x):
  return x.cpu().detach().numpy()


def show_images(x,zoom=False):
    plt.imshow(np.transpose(pytorch_to_numpy(x), (1, 2,0)))
    # if zoom:
    #     zoom_coords = (100, 150, 200, 250)  # y1, y2, x1, x2
    #     rect = Rectangle((zoom_coords[2], zoom_coords[0]),
    #                 zoom_coords[3]-zoom_coords[2],
    #                 zoom_coords[1]-zoom_coords[0],
    #                 linewidth=1.5, edgecolor='red', facecolor='none')
    #     plt.add_patch(rect)
    #     # Add zoomed inset
    #     axins = zoomed_inset_axes(ax1, zoom=2, loc="upper left")
    #     axins.imshow(original, cmap='gray')
    #     axins.set_xlim(zoom_coords[2], zoom_coords[3])
    #     axins.set_ylim(zoom_coords[1], zoom_coords[0])
    #     axins.axis("off")
    #     mark_inset(ax1, axins, loc1=2, loc2=4, fc="none", ec="red")



def get_default_device():
    """Pick GPU if available, else CPU"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')

cpu=torch.device('cpu')

device = get_default_device()


def to_device(data, device):
    """Move tensor(s) to chosen device"""
    if isinstance(data, (list,tuple)):
        return [to_device(x, device) for x in data]
    return data.to(device, non_blocking=True)

class DeviceDataLoader():
    """Wrap a dataloader to move data to a device"""
    def __init__(self, dl, device):
        self.dl = dl
        self.device = device
        
    def __iter__(self):
        """Yield a batch of data after moving it to device"""
        for b in self.dl: 
            yield to_device(b, self.device)

    def __len__(self):
        """Number of batches"""
        return len(self.dl)


def output_psnr_mse(img_orig, img_out):
    mse = torch.mean((img_orig - img_out)**2)
    psnr = 10 * torch.log10(1.0 / mse)
    return pytorch_to_numpy(psnr)
   



def projection_define(fichier):
    if fichier=="pret_drunet.pth":
        projection_init=import_pretrained_drunet(Modeles_file+fichier,device)
    else:
        projection_init=torch.jit.load(Modeles_file+fichier+".pt")
        projection_init.eval()
    return projection_init


#=======================================================================
#============================= DATASETS ================================
#=======================================================================



transform = transforms.Compose([
    gaussian_noise
])
#=========== Generation of the dataset structure ============

test_dataset = CustomDataset(dataset_size=test_size, root_dir="data/CelebA",train=False,
                                                transform=transform)



test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size_test,
                                                                shuffle=False, pin_memory=True,
                                                                num_workers=test_loader_workers)


test_loader = DeviceDataLoader(test_loader, device)




#====== Test set we consider for our experiments ======
iterative=iter(test_loader)
noised,inputs=next(iterative)

def Denoising():
    D = DRUNet()
    D.load_state_dict(torch.load("DRUNET_CelebA/Modele_CelebA/pret_drunet.pth", map_location=device))
    D = D.to(device)
    sigma=0.07
    def Denoiser(x):
        return D(x,1)
    return Denoiser


def Denoising_2():
    D = DRUNet()
    D.load_state_dict(torch.load("DRUNET_CelebA/Modele_CelebA/pret_drunet.pth", map_location=device))
    D = D.to(device)
    sigma=0.07
    def Denoiser(x):
        return 1000*D(x,0.1)
    return Denoiser

def choix(strr):
    if strr=="oui":
        proj=Denoising()
    else:
        proj=Denoising_2()
    return proj

Model=choix("oui")
print(output_psnr_mse(Model(noised),inputs))

print(noised.size())