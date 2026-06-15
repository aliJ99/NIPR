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



def pytorch_to_numpy(x):
  return x.cpu().detach().numpy()


def show_images(x):
    plt.imshow(np.transpose(pytorch_to_numpy(x), (1, 2,0)),vmin=0,vmax=1)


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


#==================================================================
#=============== PREPARE THE OUTPUT FILE ==========================
#==================================================================


date_model=str(date.today())

newpath = cluster_path+"Modele/"+date_model

if not os.path.exists(newpath):
    os.makedirs(newpath)
else:
    k=1
    while os.path.exists(newpath):
        newpath = cluster_path+"Modele/"+date_model+"_"+str(k)
        k+=1
    os.makedirs(newpath)

cluster_path=newpath


#=======================================================================
#=========================== DEFINE DRUNET =============================
#=======================================================================


Drunet = UNetRes(in_nc=nc, out_nc=nc, nc=[64, 64, 128, 128], nb=2, act_mode='E', downsample_mode='strideconv', upsample_mode='convtranspose')

to_device(Drunet,device)



#=======================================================================
#========================== DATASETS IMPORT ============================
#=======================================================================
gaussian_noise = AddNoiseRandom(std_range=[0.0, 1], percent=fixed_point_ratio)


# Load MNIST dataset and create a subset
transform = transforms.Compose([
    gaussian_noise
])



train_dataset = CustomDataset(dataset_size=train_data_size, root_dir="data/CelebA",train=True,
                                                transform=transform)



train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size_train,
                                                                shuffle=False, pin_memory=True,
                                                                num_workers=train_loader_workers)

test_dataset = CustomDataset(dataset_size=eval_data_size, root_dir="data/CelebA",train=False,
                                                transform=transform)



test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size_test,
                                                                shuffle=False, pin_memory=True,
                                                                num_workers=train_loader_workers)


train_loader = DeviceDataLoader(train_loader, device)
test_loader = DeviceDataLoader(test_loader, device)


#==================================================================
#=============== Print hyperparameters and nn architecture ========
#==================================================================

pytorch_total_params = sum(p.numel() for p in Drunet.parameters() if p.requires_grad)

with open(newpath+"/Architecture_n_HP.txt", 'w') as f:
    f.write("Architure\n")
    f.write(str(Drunet)+'\n')
    f.write("Parameter number : "+str(pytorch_total_params)+"\n")
    f.write("Learning_rate : "+str(learning_rate)+"\n")
    f.write("Batch size : "+str(batch_size)+"\n")
    f.write("Dataset size : "+str(train_data_size)+"\n")
    f.write("Number of epochs : "+str(epochs)+"\n")
    f.write("SRR Coefficient : "+str(lambda_srr)+"\n")
    f.write("SOR Coefficient : "+str(lambda_sor)+"\n")

  


#=======================================================================
#=============================   LOSS    ===============================
#=======================================================================

criterion1=nn.MSELoss()

def criterion(outputs,inputs):

    inputs_flattened=inputs.view(-1,nc*image_size*image_size)
    inputs_flattened=torch.norm(inputs_flattened,p=2,dim=1)

    diff=(inputs-outputs).view(-1,nc*image_size*image_size)
    diff=torch.norm(diff,p=2,dim=1)

    Q_FixP=torch.mean(diff/inputs_flattened)

    return Q_FixP

def sor(outputs,inputs):
    diff=(inputs-outputs).view(-1,nc*image_size*image_size)
    outputs_flattened=outputs.view(-1,nc*image_size*image_size)
    orth_vec=diff*outputs_flattened

    Norme_outputs=torch.norm(outputs_flattened,p=2,dim=1)
    Norme_diff=torch.norm(diff,p=2,dim=1)

    Q_orth=torch.mean(torch.abs(torch.sum(orth_vec, dim=1)/(Norme_diff*Norme_outputs+0.0001)))   #SOR LOSS
    
    return Q_orth



# image,noiseless=next(iter(train_loader))
# print(image.size())
# show_images(image[0])
# plt.savefig("DRUNET_CelebA/img.png")
# plt.close()

#=======================================================================
#============================= Training Loop ===========================
#=======================================================================

optimizer = optim.Adam(Drunet.parameters(), lr=learning_rate)
scheduler = StepLR(optimizer, step_size=500, gamma=0.5)



start_time=time.time()
losses=[]
MSE_vec=[]
FixP_vec=[]
orth_vec=[]
val_losses=[] 
val_MSE_vec=[]
val_FixP_vec=[]   
val_orth_vec=[]

for epoch in range(epochs):
    Drunet.train()
    running_loss = 0.0
    running_MSE = 0.0
    running_FixP = 0.0
    running_orth=0.0

    for i, data in enumerate(train_loader, 0):
        noised, noiseless = data
        optimizer.zero_grad()
        torch.autograd.set_detect_anomaly(True)
        mask=0
        outputs = Drunet(noised)
        MSE=criterion1(outputs,noiseless)
        if lambda_srr==0:
            loss=MSE
            FixP=torch.zeros(1)
        else:
            outputs2 = Drunet(outputs)
            FixP = criterion(outputs2, outputs)
            loss=MSE+lambda_srr*FixP
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        running_MSE += MSE.item()
        running_FixP += FixP.item()


    losses.append(running_loss/len(train_loader))
    MSE_vec.append(running_MSE/len(train_loader))
    FixP_vec.append(running_FixP/len(train_loader))

    
    Drunet.eval()
    best_loss=1000
    val_loss=0
    val_MSE_loss=0
    val_FixP_loss=0
    val_orth_loss=0
    with torch.no_grad():
        for i, data in enumerate(test_loader,0):
            noised,noiseless=data
        #  making predictions
            outputs = Drunet(noised)
            outputs2 = Drunet(outputs)
            MSE=criterion1(outputs,noiseless)
            FixP = criterion(outputs2, outputs)
            val_loss += loss.item()
            val_MSE_loss += MSE.item()
            val_FixP_loss += FixP.item()
            if val_loss<best_loss:
                best_model_scripted = torch.jit.script(Drunet)
                best_loss=val_loss
        val_losses.append(val_loss/len(test_loader))
        val_MSE_vec.append(val_MSE_loss/len(test_loader))
        val_FixP_vec.append(val_FixP_loss/len(test_loader))


    if epoch%visualize_interval==0:

        print(f'Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader)}, Validation Loss :{val_loss/len(test_loader)}')


#==================================================================
#=============== Print Loss (MSE & SRR for training and test)======
#==================================================================


torch.save(Drunet, cluster_path+'/Drunet_CelebA')
model_scripted = torch.jit.script(Drunet) # Export to TorchScript
model_scripted.save(cluster_path+"/Drunet_CelebA.pt")
best_model_scripted.save(cluster_path+"/BEST_Drunet_CelebA.pt")

plt.close()


for i in range(0,len(losses)):
    losses[i]=float(np.log10(losses[i]+0.001))
plt.plot(losses)
plt.grid(True)
plt.title("Loss")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.savefig(cluster_path+'/Loss_entrainement.png')
plt.close()


for i in range(0,len(val_losses)):
    val_losses[i]=float(np.log10(val_losses[i]+0.001))
plt.plot(val_losses)
plt.grid(True)
plt.title("Loss")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.savefig(cluster_path+'/Loss_validation.png')
plt.close()

for i in range(0,len(MSE_vec)):
    losses[i]=float(np.log10(MSE_vec[i]+0.001))
plt.plot(MSE_vec)
plt.grid(True)
plt.title("Loss")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.savefig(cluster_path+'/Loss_MSE_entrainement.png')
plt.close()


for i in range(0,len(val_MSE_vec)):
    val_losses[i]=float(np.log10(val_MSE_vec[i]+0.001))
plt.plot(val_MSE_vec)
plt.grid(True)
plt.title("Loss")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.savefig(cluster_path+'/Loss_MSE_validation.png')
plt.close()

for i in range(0,len(FixP_vec)):
    losses[i]=float(np.log10(FixP_vec[i]+0.001))
plt.plot(FixP_vec)
plt.grid(True)
plt.title("Loss")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.savefig(cluster_path+'/Loss_FixP_entrainement.png')
plt.close()



for i in range(0,len(val_FixP_vec)):
    val_losses[i]=float(np.log10(val_FixP_vec[i]+0.001))
plt.plot(val_FixP_vec)
plt.grid(True)
plt.title("Loss")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.savefig(cluster_path+'/Loss_FixP_validation.png')
plt.close()



end_time=time.time()
print("Elapsed time ",end_time-start_time)


Drunet.eval()




#==================================================================
#=============== Print Test reconstruction with PSNRs =============
#==================================================================



noised,noiseless=next(iter(test_loader))
outputs = Drunet(noised)


plt.figure(figsize=(32, 8))
inputs_grid = noiseless[:10].cpu().detach().numpy()

outputs_grid = outputs[:10].cpu().detach().numpy()

for j in range(10):
    plt.subplot(3, 10, j + 1)
    show_images(noised[j])
    plt.axis('off')

    plt.subplot(3, 10, j + 11)
    show_images(outputs[j])
    plt.axis('off')

    plt.subplot(3, 10, j + 21)
    show_images(torch.abs(noiseless[j]-outputs[j]))
    plt.axis('off')

    psr=output_psnr_mse(inputs_grid[j],outputs_grid[j])
    plt.title("psnr="+f"{round(float(psr), 2):.{2}f}"+" dB")

plt.savefig(cluster_path+'/Res_validation.png')
plt.close()




