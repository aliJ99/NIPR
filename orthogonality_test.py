#!/usr/bin/env python
# coding: utf-8
import logging
import time

import numpy as np
import pandas as pd
import torch
torch.cuda.empty_cache()
import torch.optim as optim

from drunet_architecture import UNetRes
from dataset import CustomDataset
from hyperparameters import *
from misc import Timer, create_folder
from Transformations import AddNoiseRandom


import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import StepLR
import torch.nn.parallel
from datetime import date,datetime
import os
import random
import gc

def get_tensor_memory_usage():
    tensor_sizes = []
    
    for obj in gc.get_objects():
        if torch.is_tensor(obj) and obj.is_cuda:
            num_bytes = obj.element_size() * obj.nelement()
            tensor_sizes.append((num_bytes, obj.shape, obj.dtype))
    
    # Sort by size in descending order
    tensor_sizes.sort(reverse=True, key=lambda x: x[0])

    # Display top variables
    for size, shape, dtype in tensor_sizes:
        print(f"Size: {size / (1024**2):.2f} MB, Shape: {shape}, Type: {dtype}")

get_tensor_memory_usage()





training=True

def memory_stats():
    print(torch.cuda.memory_allocated()/1024**2)
    print(torch.cuda.memory_cached()/1024**2)

def del_variable_and_cash(la_variable):
    del la_variable
    torch.cuda.empty_cache()

def pytorch_to_numpy(x):
  return x.cpu().detach().numpy()


def show_images(x):
    plt.imshow(np.transpose(pytorch_to_numpy(x), (1, 2,0)))

def Average_PSNR(test_loader,image_size,modele,recovery):
    running_l=0
    for i, data in enumerate(test_loader, 0):
                inputs, original = data
                with torch.no_grad():
                    outputs = modele(inputs)
                if recovery:
                    MSE=(1/(image_size*image_size))*(torch.sum((original-outputs)**2,dim=(2,3)))
                else:
                    MSE=(1/(image_size*image_size))*(torch.sum((inputs-outputs)**2,dim=(2,3)))
                Tableau=10 * torch.log10(1.0 / MSE)
                # print(Tableau.size())
                running_l += torch.mean(Tableau).item()
    return (running_l/(len(test_loader)))


def noised_images(epsilon,inputs,device):
    return torch.clamp(inputs+torch.randn_like(inputs,device=device) *epsilon,0,1)


def get_default_device():
    """Pick GPU if available, else CPU"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')

cpu=torch.device('cpu')
device = get_default_device()
print(device)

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
    mse = np.mean((img_orig - img_out)**2)
    psnr = 10 * np.log10(1.0 / mse)
    return psnr


#=======================================================================
#============================ HYPER-PARAMETER ==========================
#=======================================================================

num_block=20
size_block=10
operation="Simple"
# Hyperparameters
batch_size = 64
learning_rate = 0.0001
epochs = 10# Increase the total number of epochs
subset_size = 9000  # Change this to the desired subset size
visualize_interval = 10  # Visualize results every 10 epochs    
fixed_point_ratio=0.0
test_size=500

#=======================================================================
#============================= DATASETS ================================
#=======================================================================
gaussian_noise = AddNoiseRandom(std_range=[0,1], percent=fixed_point_ratio)


# Load MNIST dataset and create a subset
transform = transforms.Compose([
    gaussian_noise
])

test_dataset = CustomDataset(dataset_size=200, root_dir="data/CelebA",train=False,
                                                transform=transform)



test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64,
                                                                shuffle=False, pin_memory=True,
                                                                num_workers=train_loader_workers)

test_loader = DeviceDataLoader(test_loader, device)

#=======================================================================
#=============================   LOSS    ==============================
#=======================================================================


def criterion_MSE(inputs,outputs):
    criterion1 = nn.MSELoss()
    with torch.no_grad():
        MSE=criterion1(inputs,outputs)
    
    return MSE

def criterion_Orthogonality(inputs_torch,outputs):
    inputs=pytorch_to_numpy(inputs_torch)
    outputs=pytorch_to_numpy(outputs)
    diff=inputs-outputs
    diff=np.reshape(diff,(-1,nc*image_size*image_size))
    outputs=np.reshape(outputs,(-1,nc*image_size*image_size))

    Scalar_prod=np.array([np.abs((np.dot(diff[i],outputs[i])/(np.linalg.norm(outputs[i])*np.linalg.norm(diff[i])))) for i in range(0,len(outputs))])

    return Scalar_prod

def compare_distances(inputs_torch,outputs):
    inputs=pytorch_to_numpy(inputs_torch)
    outputs=pytorch_to_numpy(outputs)
    diff=inputs-outputs
    diff=np.reshape(diff,(-1,nc*image_size*image_size))
    outputs=np.reshape(outputs,(-1,nc*image_size*image_size))

    Difference=np.array([np.linalg.norm(diff[i])/(np.linalg.norm(outputs[i])) for i in range(0,len(outputs))])

    return Difference

def criterion(outputs,inputs):

    inputs_flattened=inputs.view(-1,nc*image_size*image_size)
    inputs_flattened=torch.norm(inputs_flattened,p=2,dim=1)

    diff=(inputs-outputs).view(-1,nc*image_size*image_size)
    diff=torch.norm(diff,p=2,dim=1)

    Q_FixP=torch.mean(diff/inputs_flattened)

    return Q_FixP


# #=======================================================================
# #===================== Orthogonality Print ===========================
# #=======================================================================

folder=cluster_path+'Modele_CelebA/'
Modele=["0","0.001","0.005","0.01","0.1"]

Param=[[True,True],[False,True],[False,False]]
inputs_torch,noiseless=next(iter(test_loader))

for modele in Modele:
    fichier=folder+modele+".pt"
    torch.cuda.empty_cache()
    projection=torch.jit.load(fichier,map_location=device)
    projection.eval()

    print("\n===============================")
    print(fichier)
    print("===============================")


    with torch.no_grad():
        outputs=projection(inputs_torch)
        outputs2=projection(outputs)


        print("MSE",modele,criterion_MSE(outputs,noiseless).item())

        print("FixP",modele,criterion(outputs2, outputs))

    

            # Scalar_prod=compare_distances(inputs_torch,outputs)
            # print("Mean Scalar Product",np.mean(Scalar_prod),"\nVariance",np.var(Scalar_prod))







# print("Inputs : Random")
# del inputs
# del outputs
# del test_loader
# del test_dataset
# del noised
# torch.cuda.empty_cache()




# Sample=4
# Loss=0
# for i in range(Sample):
#     inputs=torch.rand((200,3,image_size,image_size),device=device)
#     memory_stats()
#     with torch.no_grad():
#         outputs=projection(inputs)
#         Loss+=criterion_Orthogonality(inputs,outputs,1)
#     del inputs
#     del outputs
#     del test_loader
#     torch.cuda.empty_cache()

# print(Loss/Sample)

