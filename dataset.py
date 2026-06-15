
import torch
import pandas as pd
from torchvision.io import read_image
from torchvision import transforms

import numpy as np


def get_img(img_path="../images/cameraman.tif"):
    img = torchvision.io.read_image(img_path).type(torch.float32) / 255
    return img


class CustomDataset(torch.utils.data.Dataset):
 
    def __init__(self, dataset_size=4096, root_dir="data/CelebA",train=True, transform=None,grayscale=False):
        torch.utils.data.Dataset.__init__(self)
        self.length = dataset_size
        self.transform = transform
        self.train=train
        self.grayscale=grayscale
        if self.train:
            self.root_dir = root_dir+"/CelebA_train"
        else:
            self.root_dir = root_dir+"/CelebA_test"

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        GRAY_transform=transforms.Compose([
            transforms.Grayscale(num_output_channels=1)
        ])
        structure = read_image(self.root_dir+"/"+str(np.array(index))+".png")/255
        if self.grayscale:
            structure=GRAY_transform(structure)
        if self.transform is not None:
            with torch.no_grad():
                corrupted = self.transform(structure)
        else:
            corrupted = structure
 
        return corrupted, structure


