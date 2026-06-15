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
    
    nb_iter=200
    x_best = y
    l2_loss_best = 10000.0
    best_mu = 1
    # x_init=x_init_inverse(y).view((1,nc,image_size, image_size))
    # x_init=y.view((1,nc,image_size, image_size))
    x_init=torch.rand((1,nc,image_size, image_size),device=device)
    norme_ref=torch.linalg.norm(x_hat).item()

    Metrics=[]

    data_best=[]

    for _ in range(ite_greed):
        curr_mu = best_mu
        for cst_1 in [0.8, 0.9, 1.0, 1.1, 1.25]:
            data=[]
            mu = cst_1 * curr_mu
            x = x_init
            x_best_iter=x_init
            l2_best_iter = 100000.0

            for idx in range(200):
                with torch.no_grad():
                    z=x
                    Az=mult_A(z)
                    z = z - mu * mult_A.t(Az-y)
                    x=D(z)

                     
                    # Az=mult_A(x)
                    # metrics
                    if residu_Ax:
                        l2_loss = torch.linalg.norm(mult_A(x)-y)/torch.linalg.norm(y)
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

    data_best=torch.stack(data_best)

    PSNR_best=np.array([output_psnr_mse(data_best[i],x_hat).item() for i in range(len(data_best))])
    if residu_Ax:
            Loss_best=np.array([(torch.linalg.norm(mult_A(data_best[i])-y).item()/torch.linalg.norm(mult_A(x_best)-y).item()) for i in range(len(data_best))])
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
    

    x_to_print=[data_best[ite_max]]
    for n_i in [10,50,100]:
        Offset_1=np.abs(np.max(Loss_best[ite_max:ite_max+n_i])-Loss_best[ite_max])
        if ite_max+n_i>len(data_best):
            n_i=len(data_best)-1-ite_max
        if ite_max==len(data_best)-1:
            Offset_2=0
            x_to_print.append(data_best[ite_max])
        else:
            Aux=data_best[ite_max:(ite_max+n_i-1)]-data_best[ite_max+1:ite_max+n_i]
            Offset_2=torch.linalg.norm(Aux.view(len(Aux),-1),dim=1)
            Aux=data_best[ite_max:ite_max+n_i-1]
            Offset_2=(torch.sum(Offset_2/torch.linalg.norm(Aux.view(len(Aux),-1),dim=1))).item()
            x_to_print.append(data_best[ite_max+n_i])
        print(n_i,Offset_2)
        Metrics.append(np.array([Offset_1,Offset_2]))
        
    
    

    return x_to_print,ite_max,PSNR_best,Loss_best,np.array(Metrics),best_mu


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

# param=[["SRR","0.005",False],["PGD","0",False],["SOR","0.1_1",False]]
param=[["SRR","0.005",False],["PGD","0",False]]
#param=[["SRR","0.005",False],["PGD","0",False],["SRR0.001","0.001",False],["SRR0.01","0.01",False],["SRR0.1","0.1",False]]

param[0][0]=param[0][0]+"_"+param[0][1]
print(param)
#param=[["SOR","0.1_1",False],["GMRED","0_1",False],["PGD","0_1",False]]
#param=[["GS_PNP","pret_drunet.pth",False]]

residu_Ax=True
if residu_Ax:
    res_ax="res_"
else:
    res_ax=""

start_time=time.time()

# for i in range(len(inputs)):
#     show_images(inputs[i])
#     plt.xticks([])
#     plt.yticks([])
#     plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/Original/'+str(i)+'.png',bbox_inches='tight')
#     plt.close()

# # #========================== INPAINTING ==============


# Inverse_problem="Inpainting"
# print(Inverse_problem)
# for sigma in [0.02]:
#     gaussian_noise = AddNoise(std_range=[sigma, sigma])
#     for ratio in [0.4]:
#         if Inverse_problem=="SUPRES":
#             mult_A=Mult_A_sup_res(factor,blur,image_size)
#             inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])
#             method_param=factor
#             psnr=-2000
#             ssim=-2000
#         elif Inverse_problem=="GBlur":
#             mult_A=Mult_A_Gb()
#             inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])
#             method_param=0
#             psnr=[output_psnr_mse(inputs_noisy[i],inputs[i]) for i in range(len(inputs))]
#             ssim_value= [ssim_compute(inputs_noisy[i], inputs[i]) for i in range(len(inputs))]
#             factor=1
#         else:
#             mult_A=Mult_A(ratio,image_size)
#             inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])
#             psnr=[output_psnr_mse(inputs_noisy[i],inputs[i]) for i in range(len(inputs))]
#             ssim_value= [ssim_compute(inputs_noisy[i], inputs[i]) for i in range(len(inputs))]
#             method_param=ratio
#             factor=1



#         for i in range(len(inputs)):
#             show_images(inputs_noisy[i],True,factor=factor,psnr=psnr[i],ssim=ssim_value[i])
#             plt.xticks([])
#             plt.yticks([])
#             time.sleep(1)
#             plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+'_Noisy_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
#             plt.close()




#         for P in param:
#             all_mu=[]
#             method,fichier,SNORE=P
#             Psnr=[]
#             Ssims=[]
#             epoch_convergence=[]
#             stability_10=[]
#             stability_50=[]
#             stability_100=[]
#             all_losses=[]
#             projection=projection_define(fichier)
#             for i in range(len(inputs)):
#                 X,epochs,data,Loss,Metrics,mu=pnp_pgm(mult_A,inputs[i],inputs_noisy[i],projection)
#                 x_min,x10,x50,x100=X

#                 show_images(x_min[0],psnr=output_psnr_mse(x_min,inputs[i]),ssim=ssim_compute(x_min[0], inputs[i]))
#                 plt.xticks([])
#                 plt.yticks([])
#                 time.sleep(1)
#                 plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_"+method+'_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
#                 plt.close()

#                 show_images(x10[0],psnr=output_psnr_mse(x10,inputs[i]),ssim=ssim_compute(x10[0], inputs[i]))
#                 plt.xticks([])
#                 plt.yticks([])
#                 time.sleep(1)
#                 plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_10_"+method+'_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
#                 plt.close()

#                 show_images(x50[0],psnr=output_psnr_mse(x50,inputs[i]),ssim=ssim_compute(x50[0], inputs[i]))
#                 plt.xticks([])
#                 plt.yticks([])
#                 time.sleep(1)
#                 plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_50_"+method+'_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
#                 plt.close()

#                 show_images(x100[0],psnr=output_psnr_mse(x100,inputs[i]),ssim=ssim_compute(x100[0], inputs[i]))
#                 plt.xticks([])
#                 plt.yticks([])
#                 time.sleep(1)
#                 plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_100_"+method+'_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
#                 plt.close()

                

#                 np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_"+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',Loss)
#                 Psnr.append(output_psnr_mse(x_min,inputs[i]))
#                 Ssims.append(ssim_compute(x_min[0], inputs[i]))
#                 epoch_convergence.append(epochs)

#                 stability_10.append(Metrics[0])
#                 stability_50.append(Metrics[1])
#                 stability_100.append(Metrics[2])

#                 all_losses.append(Loss)
#                 all_mu.append(mu)


#             all_mu=np.array(all_mu)
#             all_losses=np.array(all_losses)
#             Psnr=np.array(Psnr)
#             stability_10=np.array(stability_10)
#             stability_50=np.array(stability_50)
#             stability_100=np.array(stability_100)

#             epoch_convergence=np.array(epoch_convergence)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/PSNR_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',Psnr)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/SSIM_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',Ssims)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/epoch_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',epoch_convergence)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/stability_10_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',stability_10)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/stability_50_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',stability_50)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/stability_100_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',stability_100)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/mu_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',all_mu)
#             print(method,fichier,method_param,sigma,"PSNR :", np.mean(Psnr),np.std(Psnr))
            

            


# # #============================== SUPRES ==========================

Inverse_problem="SUPRES"
print(Inverse_problem)
for sigma in [0.02]:
    gaussian_noise = AddNoise(std_range=[sigma, sigma])
    for factor in [2]:
        if factor==3:
            blur=1.3
        if Inverse_problem=="SUPRES":
            mult_A=Mult_A_sup_res(factor,blur,image_size)
            inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])
            method_param=factor
            psnr=[-2000 for i in range(len(inputs))]
            ssim_value=[-2000 for i in range(len(inputs))]
        elif Inverse_problem=="GBlur":
            mult_A=Mult_A_Gb()
            inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])
            method_param=0
            psnr=[output_psnr_mse(inputs_noisy[i],inputs[i]) for i in range(len(inputs))]
            ssim_value= [ssim_compute(inputs_noisy[i], inputs[i]) for i in range(len(inputs))]
            factor=1
        else:
            mult_A=Mult_A(ratio,image_size)
            inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])
            psnr=[output_psnr_mse(inputs_noisy[i],inputs[i]) for i in range(len(inputs))]
            ssim_value= [ssim_compute(inputs_noisy[i], inputs[i]) for i in range(len(inputs))]
            method_param=ratio
            factor=1

        for i in range(len(inputs)):
            show_images(inputs_noisy[i],True,factor=factor,psnr=psnr[i],ssim=ssim_value[i])
            plt.xticks([])
            plt.yticks([])
            plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+'_Noisy_'+str(method_param)+'_'+str(blur)+'_'+str(sigma)+'.png',bbox_inches='tight')
            plt.close()



        for P in param:
            all_mu=[]
            method,fichier,SNORE=P
            Psnr=[]
            Ssims=[]
            epoch_convergence=[]
            stability_10=[]
            stability_50=[]
            stability_100=[]
            all_losses=[]
            projection=projection_define(fichier)
            for i in range(len(inputs)):
                X,epochs,data,Loss,Metrics,mu=pnp_pgm(mult_A,inputs[i],inputs_noisy[i],projection)
                x_min,x10,x50,x100=X

                show_images(x_min[0],psnr=output_psnr_mse(x_min,inputs[i]),ssim=ssim_compute(x_min[0], inputs[i]))
                plt.xticks([])
                plt.yticks([])
                time.sleep(1)
                plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_"+method+'_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
                plt.close()

                show_images(x10[0],psnr=output_psnr_mse(x10,inputs[i]),ssim=ssim_compute(x10[0], inputs[i]))
                plt.xticks([])
                plt.yticks([])
                time.sleep(1)
                plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_10_"+method+'_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
                plt.close()

                show_images(x50[0],psnr=output_psnr_mse(x50,inputs[i]),ssim=ssim_compute(x50[0], inputs[i]))
                plt.xticks([])
                plt.yticks([])
                time.sleep(1)
                plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_50_"+method+'_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
                plt.close()

                show_images(x100[0],psnr=output_psnr_mse(x100,inputs[i]),ssim=ssim_compute(x100[0], inputs[i]))
                plt.xticks([])
                plt.yticks([])
                time.sleep(1)
                plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_100_"+method+'_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
                plt.close()

                

                np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_"+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',Loss)
                Psnr.append(output_psnr_mse(x_min,inputs[i]))
                Ssims.append(ssim_compute(x_min[0], inputs[i]))
                epoch_convergence.append(epochs)

                stability_10.append(Metrics[0])
                stability_50.append(Metrics[1])
                stability_100.append(Metrics[2])

                all_losses.append(Loss)
                all_mu.append(mu)


            all_mu=np.array(all_mu)
            all_losses=np.array(all_losses)
            Psnr=np.array(Psnr)
            stability_10=np.array(stability_10)
            stability_50=np.array(stability_50)
            stability_100=np.array(stability_100)

            epoch_convergence=np.array(epoch_convergence)
            np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/rebut_PSNR_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',Psnr)
            np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/rebut_SSIM_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',Ssims)
            np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/epoch_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',epoch_convergence)
            np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/rebut_stability_10_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',stability_10)
            np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/rebut_stability_50_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',stability_50)
            np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/rebut_stability_100_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',stability_100)
            np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/mu_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',all_mu)
            print(method,fichier,method_param,sigma,"PSNR :", np.mean(Psnr),np.std(Psnr))
            


# # # # #============================== GBLUR ==========================


# Inverse_problem="GBlur"
# print(Inverse_problem)
# for sigma in [0.02]:
#     gaussian_noise = AddNoise(std_range=[sigma, sigma])
#     for factor in [2]:
#         if Inverse_problem=="SUPRES":
#             mult_A=Mult_A_sup_res(factor,blur,image_size)
#             inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])
#             method_param=factor
#             psnr=[-2000 for i in range(len(inputs))]
#             ssim_value=[-2000 for i in range(len(inputs))]
#         elif Inverse_problem=="GBlur":
#             mult_A=Mult_A_Gb()
#             inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])
#             method_param=0
#             psnr=[output_psnr_mse(inputs_noisy[i],inputs[i]) for i in range(len(inputs))]
#             ssim_value= [ssim_compute(inputs_noisy[i], inputs[i]) for i in range(len(inputs))]
#             factor=1
#         else:
#             mult_A=Mult_A(ratio,image_size)
#             inputs_noisy=torch.stack([gaussian_noise(mult_A(inputs[i]))for i in range(len(inputs))])
#             psnr=[output_psnr_mse(inputs_noisy[i],inputs[i]) for i in range(len(inputs))]
#             ssim_value= [ssim_compute(inputs_noisy[i], inputs[i]) for i in range(len(inputs))]
#             method_param=ratio
#             factor=1

#         for i in range(len(inputs)):
#             show_images(inputs_noisy[i],True,factor=factor,psnr=psnr[i],ssim=ssim_value[i])
#             plt.xticks([])
#             plt.yticks([])
#             plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+'_Noisy_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
#             plt.close()




#         for P in param:
#             all_mu=[]
#             method,fichier,SNORE=P
#             Psnr=[]
#             Ssims=[]
#             epoch_convergence=[]
#             stability_10=[]
#             stability_50=[]
#             stability_100=[]
#             all_losses=[]
#             projection=projection_define(fichier)
#             for i in range(len(inputs)):
#                 X,epochs,data,Loss,Metrics,mu=pnp_pgm(mult_A,inputs[i],inputs_noisy[i],projection)
#                 x_min,x10,x50,x100=X

#                 show_images(x_min[0],psnr=output_psnr_mse(x_min,inputs[i]),ssim=ssim_compute(x_min[0], inputs[i]))
#                 plt.xticks([])
#                 plt.yticks([])
#                 time.sleep(1)
#                 plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_"+method+'_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
#                 plt.close()

#                 show_images(x10[0],psnr=output_psnr_mse(x10,inputs[i]),ssim=ssim_compute(x10[0], inputs[i]))
#                 plt.xticks([])
#                 plt.yticks([])
#                 time.sleep(1)
#                 plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_10_"+method+'_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
#                 plt.close()

#                 show_images(x50[0],psnr=output_psnr_mse(x50,inputs[i]),ssim=ssim_compute(x50[0], inputs[i]))
#                 plt.xticks([])
#                 plt.yticks([])
#                 time.sleep(1)
#                 plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_50_"+method+'_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
#                 plt.close()

#                 show_images(x100[0],psnr=output_psnr_mse(x100,inputs[i]),ssim=ssim_compute(x100[0], inputs[i]))
#                 plt.xticks([])
#                 plt.yticks([])
#                 time.sleep(1)
#                 plt.savefig('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_100_"+method+'_'+str(method_param)+'_'+str(sigma)+'.png',bbox_inches='tight')
#                 plt.close()

                

#                 np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/'+str(i)+"_"+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',Loss)
#                 Psnr.append(output_psnr_mse(x_min,inputs[i]))
#                 Ssims.append(ssim_compute(x_min[0], inputs[i]))
#                 epoch_convergence.append(epochs)

#                 stability_10.append(Metrics[0])
#                 stability_50.append(Metrics[1])
#                 stability_100.append(Metrics[2])

#                 all_losses.append(Loss)
#                 all_mu.append(mu)


#             all_mu=np.array(all_mu)
#             all_losses=np.array(all_losses)
#             Psnr=np.array(Psnr)
#             stability_10=np.array(stability_10)
#             stability_50=np.array(stability_50)
#             stability_100=np.array(stability_100)

#             epoch_convergence=np.array(epoch_convergence)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/PSNR_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',Psnr)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/SSIM_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',Ssims)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/epoch_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',epoch_convergence)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/stability_10_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',stability_10)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/stability_50_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',stability_50)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/stability_100_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',stability_100)
#             np.savetxt('/beegfs/ajoundi/stable_recovery/DRUNET_CelebA/Results_finals/'+res_ax+Inverse_problem+'/mu_'+method+'_'+str(method_param)+'_'+str(sigma)+'.txt',all_mu)
#             print(method,fichier,method_param,sigma,"PSNR :", np.mean(Psnr),np.std(Psnr))
            





end_time=time.time()

print("Temps d'éxecution",end_time-start_time)










