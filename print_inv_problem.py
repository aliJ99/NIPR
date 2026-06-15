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



#=======================================================================
#============================= PGD ================================
#=======================================================================
def PGD(mult_A,xstar,y,projection):
    X=[]
    x_0 = torch.rand((nc, taille_image, taille_image),device=device)*0
    x=projection(x_0)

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
    print(output_psnr_mse(x_min,xstar))
    return x_min,epochs

#=======================================================================
#============================= DATASETS ================================
#=======================================================================


gaussian_noise = AddNoise(std_range=[0.02, 0.02])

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
k_max=20


erreur=0.02



Modeles=["0.1","0.01"]
n=len(Modeles)

indx=[11]
i=0
#MASK ALEATOIRE
sample=1
if Diff_psnr:
    for ratio in [0.2,0.4,0.6,0.8]:
        if ratio==0.2:
            plt.figure(figsize=(11, 18))
        else:
            plt.figure(figsize=(4, 18))

        mult_A=Mult_A(ratio,image_size)
        inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])

        plt.subplot(n+2, 1, i + 1+sample*0)
        show_images(inputs[indx[i]])
        plt.xticks([])
        plt.yticks([])
        if ratio==0.2:
            plt.ylabel("Original   ",rotation=0,fontsize=40,ha='right')

        plt.subplot(n+2, 1, i + 1+sample*1)
        show_images(inputs_noisy[indx[i]])
        plt.xticks([])
        plt.yticks([])
        if ratio==0.2:
            plt.ylabel("Noisy   ",rotation=0,fontsize=40,ha='right')


        for num_fichier,fichier in enumerate(Modeles):
            projection=torch.jit.load("./DRUNET_IRM/Modele_to_keep_grayscale/"+fichier+".pt")
            projection.eval()
        
            x_min,epochs=PGD(mult_A,inputs[indx[i]],inputs_noisy[indx[i]],projection)

            plt.subplot(n+2, 1, i + 1+sample*(num_fichier+2))
            show_images(x_min)
            plt.xticks([])
            plt.yticks([])
            if ratio==0.2:
                plt.ylabel(r"$\lambda= $"+fichier+"  ",rotation=0,fontsize=40,ha='right')
            plt.title("PSNR="+f"{round(float(output_psnr_mse(x_min,inputs[indx[i]])), 2):.{2}f}"+" dB",fontsize=20)


 
        plt.savefig("DRUNET_IRM/Resultat/IRM_bruitee_"+str(ratio)+".png")
        plt.close() 


for noise in [0.02,0.05]:
    gaussian_noise = AddNoise(std_range=[noise, noise])
    factor=2
    #SUP RES
    sample=4
    indx=[0,1,2,3]
    if Diff_psnr:
        for ratio in [0.2]:
            plt.figure(figsize=(19.5, 18))
            mult_A=Mult_A_sup_res(factor,blur,image_size)
            inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])

            for i in range(sample):
                for num_fichier,fichier in enumerate(Modeles):
                    projection=torch.jit.load("./DRUNET_IRM/Modele_to_keep_grayscale/"+fichier+".pt")
                    projection.eval()
                
                    x_min,epochs=PGD(mult_A,inputs[i],inputs_noisy[i],projection)

                    plt.subplot(n+2, sample, i + 1+sample*0)
                    show_images(inputs[i])
                    plt.xticks([])
                    plt.yticks([])
                    if i==0:
                        plt.ylabel("Original   ",rotation=0,fontsize=35,ha='right')



                    plt.subplot(n+2, sample, i + 1+sample*1)
                    show_images(inputs_noisy[i])
                    plt.xticks([])
                    plt.yticks([])
                    if i==0:
                        plt.ylabel("Noisy   ",rotation=0,fontsize=40,ha='right')

                    plt.subplot(n+2, sample, i + 1+sample*(num_fichier+2))
                    show_images(x_min)
                    plt.xticks([])
                    plt.yticks([])
                    if i==0:
                        plt.ylabel(r"$\lambda= $"+fichier+"  ",rotation=0,fontsize=40,ha='right')
                    plt.title("PSNR="+f"{round(float(output_psnr_mse(x_min,inputs[i])), 2):.{2}f}"+" dB",fontsize=20)


    
            plt.savefig("DRUNET_IRM/Resultat/IRM_Sup_Res_"+str(factor)+"_"+str(noise)+".png")
            plt.close() 




    factor=3
    #SUP RES
    sample=1
    indx=[0,1,2,3]
    if Diff_psnr:

        for ratio in [0.2]:
            plt.figure(figsize=(19.5, 18))
            mult_A=Mult_A_sup_res(factor,blur,image_size)
            inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])

            for i in range(sample):
                for num_fichier,fichier in enumerate(Modeles):
                    projection=torch.jit.load("./DRUNET_IRM/Modele_to_keep_grayscale/"+fichier+".pt")
                    projection.eval()
                
                    x_min,epochs=PGD(mult_A,inputs[i],inputs_noisy[i],projection)

                    plt.subplot(n+2, sample, i + 1+sample*0)
                    show_images(inputs[i])
                    plt.xticks([])
                    plt.yticks([])
                    if i==0:
                        plt.ylabel("Original   ",rotation=0,fontsize=35,ha='right')



                    plt.subplot(n+2, sample, i + 1+sample*1)
                    show_images(inputs_noisy[i])
                    plt.xticks([])
                    plt.yticks([])
                    if i==0:
                        plt.ylabel("Noisy   ",rotation=0,fontsize=40,ha='right')

                    plt.subplot(n+2, sample, i + 1+sample*(num_fichier+2))
                    show_images(x_min)
                    plt.xticks([])
                    plt.yticks([])
                    if i==0:
                        plt.ylabel(r"$\lambda= $"+fichier+"  ",rotation=0,fontsize=40,ha='right')
                    plt.title("PSNR="+f"{round(float(output_psnr_mse(x_min,inputs[i])), 2):.{2}f}"+" dB",fontsize=20)


    
            plt.savefig("DRUNET_IRM/Resultat/IRM_Sup_Res_"+str(factor)+"_"+str(noise)+".png")
            plt.close() 


