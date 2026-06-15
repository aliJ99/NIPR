#!/usr/bin/env python
# coding: utf-8
import logging
import time

import numpy as np
import pandas as pd 
import torch
import torch.optim as optim

from torchvision.io import read_image


from param import *

from drunet_architecture import UNetRes
from dataset import CustomDataset
from misc import Timer, create_folder
from Transformations import AddNoise

from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset


import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import StepLR
import torch.nn.parallel
from datetime import date,datetime
import os
import random

from pretrained_drunet import import_pretrained_drunet,DRUNet


def pytorch_to_numpy(x):
  return x.cpu().detach().numpy()


def show_images(x_original,zoom=True,factor=1,value=-1000):
    Size_x=x_original.size()

    x=np.transpose(pytorch_to_numpy(x_original.view(nc,Size_x[-1],Size_x[-2])), (1, 2,0))
    plt.imshow(x,vmin=0,vmax=1)
    plt.xticks([])
    plt.yticks([])
    ax = plt.gca()
    if zoom:
        zoom_coords = (int(100/factor), int(150/factor), int(75/factor), int(125/factor))  # y1, y2, x1, x2
        rect = Rectangle((zoom_coords[2], zoom_coords[0]),
                    zoom_coords[3]-zoom_coords[2],
                    zoom_coords[1]-zoom_coords[0],
                    linewidth=1.5, edgecolor='red', facecolor='none')
        ax.add_patch(rect)
        # Add zoomed inset
        axins = zoomed_inset_axes(ax, zoom=2, loc="upper left")
        axins.imshow(x, cmap='gray',vmin=0,vmax=1)
        axins.set_xlim(zoom_coords[2], zoom_coords[3])
        axins.set_ylim(zoom_coords[1], zoom_coords[0])
        axins.set_xticks([])
        axins.set_yticks([])
    if value>-1000:
        ax.text(0.99, 0.01, f"{round(float(value), 2):.{2}f}"+" dB",color="white", fontsize=15, ha="right", va="bottom",transform=ax.transAxes,bbox=dict(facecolor="black", alpha=0.1, boxstyle="round,pad=0.3"))

    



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
   

def Denoising():
    D = DRUNet()
    D.load_state_dict(torch.load("DRUNET_CelebA/Modele_CelebA/pret_drunet.pth", map_location=device))
    D = D.to(device)
    sigma=0.18
    def Denoiser(x):
        return D(x,sigma)
    return Denoiser



def projection_define(fichier):
    if fichier=="pret_drunet.pth":
        projection_init=Denoising()
    else:
        projection_init=torch.jit.load(Modeles_file+fichier+".pt")
        projection_init.eval()

    return projection_init




#=======================================================================
#============================= PGD =====================================
#=======================================================================

# The PGD takes xstar the original image
# y the observation
#projection, the class of the projection (ie the autoencoder)
#and outputs the recovered image and the associated convergence iteration
def PGD(mult_A,xstar,y,projection):
    X=[]
    x_0 = torch.rand((1,nc,image_size, image_size),device=device)

    x=projection(x_0).view(-1,nc,image_size,image_size)
    x=x-x.mean()+xstar.mean()

    res=mult_A(x)-y
    k=0
    norme_min=1000
    l2_min=1000
    x_min=x_0
    x_min_2=x_0
    res_inter=0
    ref=x_0
    epochs=0
    mu=1
    Min=1000


    while(torch.linalg.norm(res)>seuil and k<k_max):
        mu_bon=mu
        grad_aux=mult_A.t(res)
        for coef in [1.0]:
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
            x=projection(x_aux).view(-1,nc,image_size, image_size)
        X.append(x)
        res=mult_A(x)-y
        Norme=torch.linalg.norm(res)
        if Norme<norme_min:
            norme_min=Norme
            x_min=x
        l2norm=torch.linalg.norm(x-xstar)
        if l2norm<l2_min:
            l2_min=l2norm
            x_min_2=x
        k+=1  

    for j in range(len(X)):
        if (torch.linalg.norm(X[j]-x_min)/torch.linalg.norm(x_min))<erreur:
            epochs=j
            break

    return x_min_2,epochs


def pnp_pgm(mult_A,x_hat, y, D):

    nb_iter=150
    x_best = y
    l2_loss_best = 10000.0
    best_mu = 1
    x_init=torch.rand((1,nc,image_size, image_size),device=device)
    x_init=x_init-x_init.mean()+x_hat.mean()
    data_best=[]

    for _ in range(8):
        curr_mu = best_mu
        for cst_1 in [0.8, 0.9, 1.0, 1.1, 1.25]:
            data=[]
            mu = cst_1 * curr_mu
            x = x_init
            x_best_iter=x_init
            l2_best_iter = 1000.0
            for idx in range(nb_iter):
                with torch.no_grad():
                    
                    Az=mult_A(x)
                    z = x - mu * mult_A.t(Az - y)
                    x=D(z)
                    Az=mult_A(x)
                    # metrics
                    l2_loss = torch.linalg.norm(Az - y)

                data.append(l2_loss.item())
 
                if l2_loss < l2_best_iter:
                    l2_best_iter = l2_loss
                    x_best_iter=x



            if l2_best_iter < l2_loss_best:
                x_best = x_best_iter
                l2_loss_best = l2_best_iter
                best_mu = mu
                data_best=data
        


    return x_best, k_max,data_best



def GM_RED(mult_A,x_hat,y,D,SNORE=False):
   
    nb_iter=150
    x_best = y
    l2_loss_best = 10000.0
    best_mu = 1
    best_lambda=0.5
    x_init=torch.rand((1,nc,image_size, image_size),device=device)
    x_init=x_init-x_init.mean()+x_hat.mean()
    data_best=[]

    for _ in range(8):
        curr_mu = best_mu
        curr_lambda=best_lambda
        for cst_1 in [0.8, 0.9, 1.0, 1.1, 1.25]:
            for cst_2 in [0.8, 0.9, 1.0, 1.1, 1.25]:
                data=[]
                mu = cst_1 * curr_mu
                lam=cst_2*curr_lambda
                x = x_init
                Az=mult_A(x)
                x_best_iter=x_init
                l2_best_iter = 1000.0
                for idx in range(nb_iter):
                    with torch.no_grad():
                        if SNORE:
                            x_tilde=x+sigma*torch.randn_like(x,device=device)
                        else: 
                            x_tilde=x

                        x = x - mu * mult_A.t(Az - y)-lam*(x-D(x_tilde))

                        Az=mult_A(x)
                        # metrics
                        l2_loss = torch.linalg.norm(Az - y)

                    data.append(l2_loss.item())
    
                    if l2_loss < l2_best_iter:
                        l2_best_iter = l2_loss
                        x_best_iter=x



                if l2_best_iter < l2_loss_best:
                    x_best = x_best_iter
                    l2_loss_best = l2_best_iter
                    best_mu = mu
                    data_best=data
        


    return x_best, k_max,data_best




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
_,inputs=next(iterative)



#=======================================================================
#============================= Linear operator definition ==============
#=======================================================================


#========== Missing pixels inpainting ================
possible_indices = np.array([(i, j) for i in range(0, image_size) for j in range(0, image_size)])

class Mult_A(torch.nn.Module):

    def __init__(self, ratio, image_size):
        super().__init__()
        n, m = image_size, image_size
        num_samples = int(ratio * (n) * (m))
        selected_indices = possible_indices[np.random.choice(len(possible_indices), num_samples, replace=False)]
        random_indexes = set(map(tuple, selected_indices))
        # A = torch.ones((1, 1, n, m), dtype=torch.float32,device=device)
        # for x, y in random_indexes:
        #     A[:, :, x, y] *= 0.0
        # self.A = torch.nn.Parameter(A)
        A = torch.ones((nc,n, m),device=device)
        for i, j in random_indexes:
            A[:,i, j] *= 0.0
        self.A = A


    def forward(self, x):
        out = self.A * x
        return out

    def t(self, x):
        return self.forward(x)

#=========== Super resolution  =====================
#blur=0.7
class Mult_A_sup_res(torch.nn.Module):

    def __init__(self, factor, blur,image_size):
        super().__init__()
        self.n, self.m = image_size, image_size
        self.factor=factor
        self.blur=blur

    def forward(self, x_torch):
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
        out_channels=[]
        x_torch=x_torch.view((nc,image_size,image_size))
        for c in range(nc):
            x=x_torch[c:(c+1)]
            fx=torch.fft.fft2(x)
            ffx=torch.fft.ifft2(fgs*fx).real 
            out_channels.append(ffx[:,::self.factor,::self.factor])
        out=torch.stack(out_channels, dim=1)
        return out[0]



    def t(self, x_torch):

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

        res_full=[]

        # print("GOTO",x_torch.size())
        for c in range(nc):
            x=x_torch[c:(c+1)]
            res=torch.zeros((1,self.n,self.m),device=device)
            res[:,::self.factor,::self.factor]=x
            res=torch.fft.fft2(res)
            res=torch.fft.ifft2(res*fgs).real  
            res_full.append(res)

        out=torch.stack(res_full,dim=1)
            
        
        return out[0]




#=======================================================================
#========================= Printing result =============================
#=======================================================================

param=[["SOR","0.1",True],["GMRED","0",False],["SNORE","0",True]]

if Print:

    method="GMRED"
    if method=="SOR":
        Models_to_print=["0.1","0.1_256"]
        #Models_to_print=["0_256","0.1_256","pret_drunet.pth"]
    else:
        Models_to_print=["0"]
        if method=="SNORE":
            SNORE=True
        else:
            SNORE=False

    SNORE=True
    


    n=len(Models_to_print)
    indx=[0]
    sample_size=len(indx)
    if Inverse_problem=="SUPRES":
        to_print=[]
        plt.figure(figsize=(20, 18))
        mult_A=Mult_A_sup_res(factor,blur,image_size)
        inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])

        for i in range(sample_size):
            for num_fichier,fichier in enumerate(Models_to_print):
                projection=projection_define(fichier)

                
                #x_min,epochs,data=pnp_pgm(mult_A,inputs[indx[i]],inputs_noisy[indx[i]],projection)
                x_min,epochs=GM_RED(mult_A,inputs[indx[i]],inputs_noisy[indx[i]],projection,SNORE)

                if i==0:
                    to_print.append([data,factor,fichier])


                plt.subplot(n+2, sample_size, i + 1+sample_size*0)
                show_images(inputs[indx[i]])
                plt.xticks([])
                plt.yticks([])
                if i==0:
                    plt.ylabel("Original   ",rotation=0,fontsize=40,ha='right')


                plt.subplot(n+2, sample_size, i + 1+sample_size*1)
                show_images(inputs_noisy[indx[i]],True,factor=factor)
                plt.xticks([])
                plt.yticks([])
                if i==0:
                    plt.ylabel("Noisy   ",rotation=0,fontsize=40,ha='right')
                #plt.title("PSNR:"+f"{round(float(output_psnr_mse(inputs_noisy[indx[i]],inputs[indx[i]])), 2):.{2}f}"+"dB",fontsize=25)


                plt.subplot(n+2, sample_size, i + 1+sample_size*(num_fichier+2))
                show_images(x_min[0],value=output_psnr_mse(x_min,inputs[indx]))
                plt.xticks([])
                plt.yticks([])
                if i==0:
                    plt.ylabel(r"$\lambda= $"+fichier+"  ",rotation=0,fontsize=40,ha='right')



        plt.savefig(Result_file+method+"_celebA_Sup_Res_"+str(factor)+"_"+str(sigma)+".png")
        plt.close() 

        for i in range(len(to_print)):
            data,factor,fichier=to_print[i]
            plt.plot(data)
            plt.grid(True)
            plt.title("Loss")
            plt.ylabel("Loss")
            plt.xlabel("Epoch")
            plt.savefig('DRUNET_CelebA/losses/loss_SUPRES'+str(factor)+'_'+fichier+'_'+method+'.png')
            plt.close()


    elif Inverse_problem=="Inpainting":
        indx=0
        to_print=[]
        # inputs[indx]=read_image("DRUNET_CelebA/butterfly.png")/255
        # print(inputs[indx].size())
        for ratio in [0.2,0.5,0.8]:
            plt.figure(figsize=(10, 18))
            mult_A=Mult_A(ratio,image_size)
            inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])
            for num_fichier,fichier in enumerate(Models_to_print):
                projection=projection_define(fichier)

                if method=="SOR":
                    x_min,epochs,data=pnp_pgm(mult_A,inputs[indx],inputs_noisy[indx],projection)
                    #x_min,epochs=PGD(mult_A,inputs[indx],inputs_noisy[indx],projection)
                else:
                    x_min,epochs=GM_RED(mult_A,inputs[indx],inputs_noisy[indx],projection,SNORE)
                
                to_print.append([data,ratio,fichier])

                plt.subplot(n+2, 1, 1)
                show_images(inputs[indx],True)
                plt.xticks([])
                plt.yticks([])
                if ratio==0.2:
                    plt.ylabel("Original   ",rotation=0,fontsize=40,ha='right')
                #plt.title(""+f"{round(float(output_psnr_mse(inputs_noisy[indx],inputs[indx])), 2):.{2}f}"+" dB",fontsize=30)



                plt.subplot(n+2, 1, 2)
                show_images(inputs_noisy[indx],value=output_psnr_mse(inputs_noisy[indx],inputs[indx]))
                plt.xticks([])
                plt.yticks([])
                if ratio==0.2:
                    plt.ylabel("Noisy   ",rotation=0,fontsize=40,ha='right')

                

                plt.subplot(n+2, 1, 2+(num_fichier+1))
                show_images(x_min[0],value=output_psnr_mse(x_min,inputs[indx]))
                plt.xticks([])
                plt.yticks([])
                if ratio==0.2:
                    plt.ylabel(r"$\lambda= $"+fichier+"  ",rotation=0,fontsize=40,ha='right')



            plt.savefig(Result_file+method+"_celebA_Inpainting"+str(ratio)+"_"+str(sigma)+".png")
            plt.close() 

            for i in range(len(to_print)):
                data,ratio,fichier=to_print[i]
                plt.plot(data)
                plt.grid(True)
                plt.title("Loss")
                plt.ylabel("Loss")
                plt.xlabel("Epoch")
                plt.savefig('DRUNET_CelebA/losses/loss_'+str(ratio)+'_'+fichier+'_'+method+'.png')
                plt.close()



