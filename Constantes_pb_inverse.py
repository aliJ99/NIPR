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
from Transformations import AddNoise



import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from torch.optim.lr_scheduler import StepLR
import torch.nn.parallel
from datetime import date,datetime
import os
import random


cluster_path='./DRUNET_inv_p/Resultat'


pas=2
orthogonal=True
save_image=False
Diff_psnr=True
project=True


def noised_images(epsilon,inputs,device):

    #return (inputs+epsilon*torch.rand(len(inputs),1,28,28) )
    return torch.clamp(inputs+torch.randn_like(inputs,device=device) *epsilon,0,1)


def pytorch_to_numpy(x):
  return x.cpu().detach().numpy()


def show_images(x):
    plt.imshow(np.transpose(pytorch_to_numpy(x), (1, 2,0)),cmap="gray",vmin=0,vmax=1)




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
   
fixed_point_ratio=0.3

test_size=12

#=============================================================
#                       RIC & RLC
#=============================================================

def RIC(mult_A,xstar,y,mu):
    X=xstar-y
    num=torch.linalg.norm(X-mu*mult_A.t(mult_A(X))).item()
    den=torch.linalg.norm(X).item()
    return num/den

def RLC(xstar,x,projection):
    num=torch.linalg.norm(projection(x)-xstar).item()
    den=torch.linalg.norm(x-xstar).item()
    return num/den

#=======================================================================
#============================= PGD ================================
#=======================================================================
def PGD(mult_A,xstar,y,projection):
    X=[]
    x_0 = torch.rand((nc, taille_image, taille_image),device=device)*0
    x=projection(x_0)
    RICs=[]
    RLCs=[]

    res=mult_A(x)-y
    k=0
    norme_min=1000
    x_min=x_0
    res_inter=0
    ref=x_0
    epochs=0
    mu=1

    while(torch.linalg.norm(res)>seuil and k<k_max):
        Min=1000
        mu_bon=mu
        grad_aux=mult_A.t(res)
        for coef in [0.1,0.5,0.8,0.9,1.0,1.1,1.2,10,5]:
            mu_aux=mu*coef
            x_1=x-mu_aux*grad_aux
            res_1=mult_A(x_1)-y
            Norme_current=torch.linalg.norm(res_1)
            if Norme_current<Min:
                x_aux=x_1
                mu_bon=mu_aux
                res_aux=res_1
                Min=Norme_current   
        mu=mu_bon
        RICs.append(RIC(mult_A,xstar,x_aux,mu))
        RLCs.append(RLC(xstar,x_aux,projection))
        with torch.no_grad():
            x=projection(x_aux)
        X.append(x)
        res=mult_A(x)-y
        Norme=torch.linalg.norm(res)
        if Norme<norme_min:
            norme_min=Norme
            x_min=x
        k+=1  
    for j in range(len(X)):
        if (torch.linalg.norm(X[j]-x_min)/torch.linalg.norm(x_min))<erreur:
            epochs=j
            break
    return x_min,epochs,RICs[:30],RLCs[:30]

#=======================================================================
#============================= DATASETS ================================
#=======================================================================


gaussian_noise = AddNoise(std_range=[0.05, 0.05])

# Load MNIST dataset and create a subset
transform = transforms.Compose([
    gaussian_noise
])

test_dataset = CustomDataset(dataset_size=test_size, root_dir="data/irm",train=False,
                                                transform=transform)



test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=20,
                                                                shuffle=False, pin_memory=True,
                                                                num_workers=train_loader_workers)


test_loader = DeviceDataLoader(test_loader, device)






possible_indices = np.array([(i, j) for i in range(0, image_size) for j in range(0, image_size)])

class Mult_A(torch.nn.Module):

    def __init__(self, ratio, image_size):
        super().__init__()
        n, m = image_size, image_size
        num_samples = int(ratio * (n) * (m))
        selected_indices = possible_indices[np.random.choice(len(possible_indices), num_samples, replace=False)]
        random_indexes = set(map(tuple, selected_indices))
        A = torch.ones((nc,n, m),device=device)
        for i, j in random_indexes:
            A[:,i, j] *= 0.0
        self.A = A

    def forward(self, x):
        out = self.A * x
        return out

    def t(self, x):
        return self.forward(x)




class Mult_A_sup_res(torch.nn.Module):

    def __init__(self, factor, blur,image_size):
        super().__init__()
        self.n, self.m = image_size, image_size
        self.factor=factor
        self.blur=blur

    def forward(self, x_torch):
        x=x_torch
        fx=torch.fft.fft2(x)
        s=self.blur
        x_i = torch.arange(self.n,device=device)
        ind = (x_i>self.n/2)
        x_i[ind] = x_i[ind]-self.n
        y_i = torch.arange(self.n,device=device)
        ind = (y_i>self.n/2)
        y_i[ind] = y_i[ind]-self.n
        X,Y = torch.meshgrid(x_i,y_i)
        
        gs = torch.exp(-(X**2+Y**2)/(2*s**2))
        gs = gs/torch.sum(gs)
        fgs = torch.fft.fft2(gs)

        ffx=torch.fft.ifft2(fgs*fx).real 
        out=ffx[:,::self.factor,::self.factor]
  

        return out


    def t(self, x_torch):
        x=x_torch
        res=torch.zeros((self.n,self.m),device=device)
        res[::self.factor,::self.factor]=x
        res=torch.fft.fft2(res)
        x_i = torch.arange(self.n,device=device)
        ind = (x_i>self.n/2)
        x_i[ind] = x_i[ind]-self.n

        y_i = torch.arange(self.n,device=device)
        ind = (y_i>self.n/2)
        y_i[ind] = y_i[ind]-self.n

        X,Y = torch.meshgrid(x_i,y_i)
        s=self.blur
        
        gs = torch.exp(-(X**2+Y**2)/(2*s**2))
        gs = gs/torch.sum(gs)
        fgs = torch.fft.fft2(gs)
        res=torch.fft.ifft2(res*fgs).real  
        return res




factor=3
blur=0.7


iterative=iter(test_loader)
_,inputs=next(iterative)


mu=1
seuil=1e-6
taille_image=image_size
k_max=150


erreur=0.02



Modeles=["0","0.1","0.01"]
n=len(Modeles)

indx=[1]
for noise in [0.02]:
    gaussian_noise = AddNoise(std_range=[noise, noise])
    #SUP RES

    
    if Diff_psnr:
        for factor in [2,3]:
            mult_A=Mult_A_sup_res(factor,blur,image_size)
            inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])

            for i in indx:
                fig = plt.figure(figsize=(15, 5))
                gs = GridSpec(1, 3, figure=fig)
                # ax0=fig.add_subplot(gs[0, 0]) 
                ax1 = fig.add_subplot(gs[0,0])  # RIC
                ax2 = fig.add_subplot(gs[0, 1])  # RLC
                ax3 = fig.add_subplot(gs[0, 2])  # bottom left (will center manually)

                
                for num_fichier,fichier in enumerate(Modeles):

                    projection=torch.jit.load("./DRUNET_IRM/Modele_to_keep_grayscale/"+fichier+".pt")
                    projection.eval()
                    x_min,epochs,RIC_list,RLC_list=PGD(mult_A,inputs[i],inputs_noisy[i],projection)
                    ax1.plot(RIC_list,label=r"$\lambda=$"+fichier)
                    ax1.set_title(r"Restricted Isometry Constant $\delta_n$")
                    ax1.set_xlabel("Iterations", fontsize=10)
                    ax1.set_ylabel(r"$\frac{\|(I-\mu A A^T)(D(x_n)-\hat{x})\|_2}{\|D(x_n)-\hat{x}\|_2}$", fontsize=10)
                    ax1.set_ylim(0,1)
                    ax1.legend()

                    ax2.plot(RLC_list,label=r"$\lambda=$"+fichier)
                    ax2.set_title(r"Restricted Lipschitz Constant $\beta_n$")
                    ax2.set_xlabel("Iterations", fontsize=10)
                    ax2.set_ylabel(r"$\frac{\|D(x_n)-\hat{x}\|_2}{\|x_n-\hat{x}\|_2}$", fontsize=10)
                    ax2.set_ylim(0,1)
                    ax2.legend()


                    ax3.plot([a * b for a, b in zip(RIC_list, RLC_list)],label=r"$\lambda=$"+fichier)
                    ax3.set_title(r"$\delta_n\times\beta_n$")
                    ax3.set_xlabel("Iterations", fontsize=10)
                    ax3.set_ylabel(r"$\delta_n\times\beta_n$", fontsize=10)
                    ax3.set_ylim(0,1)
                    ax3.legend()
                    

                #fig.delaxes(fig.add_subplot(gs[1, 1]))
                plt.savefig("DRUNET_IRM/Resultat/RIC_RLC/sup_res_"+str(factor)+".png", dpi=300, bbox_inches="tight")
                plt.close()







for noise in [0.02]:
    gaussian_noise = AddNoise(std_range=[noise, noise])
    factor=3
    #SUP RES
    sample=1
    if Diff_psnr:
        for ratio in [0.2,0.4,0.6,0.8]:
            mult_A=Mult_A(ratio,image_size)
            inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])

            for i in indx:
                fig = plt.figure(figsize=(15, 5))
                gs = GridSpec(1, 3, figure=fig)
                # ax0=fig.add_subplot(gs[0, 0]) 
                ax1 = fig.add_subplot(gs[0,0])  # RIC
                ax2 = fig.add_subplot(gs[0, 1])  # RLC
                ax3 = fig.add_subplot(gs[0, 2])  # bottom left (will center manually)

                
                for num_fichier,fichier in enumerate(Modeles):


                    # ax0.imshow(pytorch_to_numpy(inputs_noisy[i,0]),cmap="gray",vmin=0,vmax=1)
                    # ax0.grid(False)
                    projection=torch.jit.load("./DRUNET_IRM/Modele_to_keep_grayscale/"+fichier+".pt")
                    projection.eval()
                    x_min,epochs,RIC_list,RLC_list=PGD(mult_A,inputs[i],inputs_noisy[i],projection)
                    ax1.plot(RIC_list,label=r"$\lambda=$"+fichier)
                    ax1.set_title(r"Restricted Isometry Constant $\delta_n$")
                    ax1.set_xlabel("Iterations", fontsize=10)
                    ax1.set_ylabel(r"$\frac{\|(I-\mu A A^T)(D(x_n)-\hat{x})\|_2}{\|D(x_n)-\hat{x}\|_2}$", fontsize=10)
                    ax1.set_ylim(0,1)
                    ax1.legend()

                    ax2.plot(RLC_list,label=r"$\lambda=$"+fichier)
                    ax2.set_title(r"Restricted Lipschitz Constant $\beta_n$")
                    ax2.set_xlabel("Iterations", fontsize=10)
                    ax2.set_ylabel(r"$\frac{\|D(x_n)-\hat{x}\|_2}{\|x_n-\hat{x}\|_2}$", fontsize=10)
                    ax2.set_ylim(0,1)
                    ax2.legend()


                    ax3.plot([a * b for a, b in zip(RIC_list, RLC_list)],label=r"$\lambda=$"+fichier)
                    ax3.set_title(r"$\delta_n\times\beta_n$")
                    ax3.set_xlabel("Iterations", fontsize=10)
                    ax3.set_ylabel(r"$\delta_n\times\beta_n$", fontsize=10)
                    ax3.set_ylim(0,1)
                    ax3.legend()
                    

                #fig.delaxes(fig.add_subplot(gs[1, 1]))
                plt.savefig("DRUNET_IRM/Resultat/RIC_RLC/Inpainting_"+str(ratio)+".png", dpi=300, bbox_inches="tight")
                plt.close()



