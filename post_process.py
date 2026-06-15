#!/usr/bin/env python
# coding: utf-8
import logging
import time

import numpy as np
import pandas as pd 
import torch
import torch.optim as optim

from torchvision.io import read_image
from skimage.metrics import structural_similarity as ssim


from param import *

from drunet_architecture import UNetRes
from dataset import CustomDataset
from misc import Timer, create_folder
from Transformations import AddNoise

from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset

from torchvision.transforms.functional import gaussian_blur
from motion_blur import apply_motion_blur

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




def show_images(x_original,zoom=True,factor=1,psnr=-1000,ssim=-1000):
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
    if psnr>-1000 or ssim>-1000:
        ax.text(0.99, 0.01, f"{round(float(psnr), 2):.{2}f}"+"/"+f"{round(float(ssim), 2):.{2}f}",color="white", fontsize=15, ha="right", va="bottom",transform=ax.transAxes,bbox=dict(facecolor="black", alpha=0.5, boxstyle="round,pad=0.3"))

    

    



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
   
def ssim_compute(img_orig,img_out):
    img_out_bis=img_out.detach().clone()
    img_orig_bis=img_orig.detach().clone()
    img_out_bis=np.transpose(pytorch_to_numpy(img_out_bis.view(nc,image_size,image_size)), (1, 2,0))
    img_orig_bis=np.transpose(pytorch_to_numpy(img_orig_bis.view(nc,image_size,image_size)), (1, 2,0))
    score, _ = ssim(img_orig_bis, img_out_bis, channel_axis=-1, full=True,data_range=1)
    return score

    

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

 
def pnp_pgm(mult_A,x_hat, y, D):
    
    nb_iter=k_max
    x_best = y
    l2_loss_best = 10000.0
    best_mu = 1
    # x_init=x_init_inverse(y).view((1,nc,image_size, image_size))
    # x_init=y.view((1,nc,image_size, image_size))
    x_init=torch.rand((1,nc,image_size, image_size),device=device)
    norme_ref=torch.linalg.norm(x_hat).item()



    data_best=[]

    for _ in range(ite_greed):
        curr_mu = best_mu
        for cst_1 in [0.8, 0.9, 1.0, 1.1, 1.25]:
            data=[]
            mu = cst_1 * curr_mu
            x = x_init
            x_best_iter=x_init
            l2_best_iter = 100000.0

            for idx in range(nb_iter):
                with torch.no_grad():
                    z=x
                    Az=mult_A(z)
                    z = z - mu * mult_A.t(Az-y)
                    x=D(z)

                     
                    # Az=mult_A(x)
                    # metrics
                    if residu_Ax:
                        l2_loss = torch.linalg.norm(mult_A(x)-y)
                    else:
                        l2_loss = torch.linalg.norm(x-x_hat)/norme_ref

                data.append(x)

                if l2_loss < l2_best_iter:
                    l2_best_iter = l2_loss
                    x_best_iter=x
                    mu_best_iter=mu

            if l2_best_iter < l2_loss_best:
                x_best = x_best_iter
                l2_loss_best = l2_best_iter
                best_mu = mu_best_iter
                data_best=data
    
    PSNR_best=np.array([output_psnr_mse(data_best[i],x_hat).item() for i in range(len(data_best))])
    if residu_Ax:
            Loss_best=np.array([(torch.linalg.norm(mult_A(data_best[i])-mult_A(x_hat)).item()/torch.linalg.norm(mult_A(x_best)-mult_A(x_hat)).item()) for i in range(len(data_best))])
    else:
        Loss_best=np.array([(torch.linalg.norm(data_best[i]-x_hat).item()/torch.linalg.norm(x_best-x_hat).item()) for i in range(len(data_best))])
    
    Max_Loss=np.min(Loss_best)
    ite_max=0
    Stop=False
    while ite_max<len(Loss_best) and not Stop:
        if np.abs(Loss_best[ite_max]-Max_Loss)/Max_Loss<0.01:
            Stop=True
        else:
            ite_max+=1
    

    Offset=np.abs(np.max(Loss_best[ite_max:])-Loss_best[ite_max])
    



    return x_best, ite_max,PSNR_best,Loss_best,Offset









def x_init_inverse(img: torch.Tensor) -> torch.Tensor:
    """
    Fill missing (zero) pixels in an image tensor with the nearest non-zero pixel.
    
    Args:
        img (torch.Tensor): Image tensor of shape (C, H, W) or (H, W).
                            Missing pixels must be exactly 0.
    Returns:
        torch.Tensor: Image with missing pixels filled.
    """
    # Ensure 3D (C, H, W)
    if img.dim() == 2:
        img = img.unsqueeze(0)  # add channel dim

    C, H, W = img.shape

    # Create a mask: 1 where valid, 0 where missing
    mask = (img != 0).float()

    # If everything is missing -> return original
    if mask.sum() == 0:
        return img

    # Grid of pixel coordinates
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    coords = torch.stack([yy, xx], dim=-1).float().to(img.device)  # (H, W, 2)

    # Coordinates of known pixels
    known_coords = coords[mask[0] > 0]  # (N, 2)
    known_values = img[:, mask[0] > 0].T  # (N, C)

    # Flatten query coords
    query_coords = coords.view(-1, 2)  # (H*W, 2)

    # Compute squared distance to each known pixel
    dists = torch.cdist(query_coords, known_coords)  # (H*W, N)

    # Get nearest neighbor index
    nn_idx = dists.argmin(dim=1)  # (H*W,)

    # Assign nearest neighbor value
    filled_flat = known_values[nn_idx]  # (H*W, C)

    # Reshape back
    filled = filled_flat.T.view(C, H, W)

    

    return filled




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

#=========== Gaussian Blur  =====================

class Mult_A_Gb(torch.nn.Module):

    def __init__(self, kernel_size=25, sgma=3.0):
        super().__init__()
        self.kernel_size = (kernel_size, kernel_size)
        self.sigma = sgma

    def forward(self, x):
        with torch.no_grad():
            #out = apply_motion_blur(x,size=21,angle=45)
            out = gaussian_blur(x, kernel_size=self.kernel_size, sigma=self.sigma)
        return out

    def t(self, x):
        return self.forward(x)

    def forward_numpy(self, x):
        u = torch.tensor(x, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        out = self.forward(u).detach().squeeze(0).squeeze(0).numpy()
        return out



#=======================================================================
#========================= Printing result =============================
#=======================================================================

# param=[["SRR","0.01",False],["PGD","0",False]]
#param=[["SOR","0.1_1",False],["GMRED","0_1",False],["PGD","0_1",False]]
#param=[["GS_PNP","pret_drunet.pth",False]]
param=[["SRR_0.005","0.005",False]]

residu_Ax=False
if residu_Ax:
    res_ax="res_"
else:
    res_ax=""



# # #========================== INPAINTING ==============

path="/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results/"+res_ax
save_path="/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/curves/"+res_ax

Inverse_problem="Inpainting"
ratios=[0.4]
sigmas=[0.02]
n_th=
# Inverse_problem="SUPRES"
# ratios=[2]
# sigmas=[0.02]

# Inverse_problem="GBlur"
# ratios=[0]
# sigmas=[0.02]

Methods=["PGD"]
for method in Methods:
    all_losses=[]
    for sigma in [0.02]:
        for ratio in [0]:
            for i in range(len(inputs)): ######TO CHAAAAAAANGE
                plot=np.loadtxt(f"{path}{Inverse_problem}/{i}_{method}_{ratio}_{sigma}.txt")
                if i == 10:
                    # Courbe en bleu
                    plt.plot(plot, color='blue', linestyle='--', alpha=0.9)

                    # Choix du nᵗʰ point
                    n = n_th  # définir n_th avant la boucle
                    
                    if 0 <= n < len(plot):
                        # Marquer le point en noir
                        plt.plot(n, plot[n], 'ko')  # 'k' = noir, 'o' = cercle

                        # Ajouter le nom "n_th"
                        plt.text(n, plot[n], r"i_{min}", ha='left', va='bottom')

                    n = n_th+10  # définir n_th avant la boucle
                    
                    if 0 <= n < len(plot):
                        # Marquer le point en noir
                        plt.plot(n, plot[n], 'ko')  # 'k' = noir, 'o' = cercle

                        # Ajouter le nom "n_th"
                        plt.text(n, plot[n], r"i_{min}+10", ha='left', va='bottom')

                    n = n_th+50  # définir n_th avant la boucle
                    
                    if 0 <= n < len(plot):
                        # Marquer le point en noir
                        plt.plot(n, plot[n], 'ko')  # 'k' = noir, 'o' = cercle

                        # Ajouter le nom "n_th"
                        plt.text(n, plot[n], r"i_{min}+50", ha='left', va='bottom')

                    n = n_th+100  # définir n_th avant la boucle
                    
                    if 0 <= n < len(plot):
                        # Marquer le point en noir
                        plt.plot(n, plot[n], 'ko')  # 'k' = noir, 'o' = cercle

                        # Ajouter le nom "n_th"
                        plt.text(n, plot[n], r"i_{min}+100", ha='left', va='bottom')
                        
                else:
                    plt.plot(plot,color='red',linestyle='--',alpha=0.25)
                    
                all_losses.append(plot)
    all_losses=np.array(all_losses)           
    plt.grid(True)
    plt.ylabel(r"$\frac{\|x-\hat{x}\|}{\|x_{\min}-\hat{x}\|}$")
    plt.xlabel("Iterations")
    plt.ylim(1,5)
    ymin = all_losses.min(axis=0)
    ymax = all_losses.max(axis=0)
    plt.fill_between([i for i in range(150)],ymin, ymax, color='tan', alpha=0.8)
    plt.savefig(f"{save_path}{Inverse_problem}/{method}_{ratio}_{sigma}.png",bbox_inches='tight')
    plt.close()










