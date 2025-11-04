from torch.utils import data
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import random
import os
from torchvision import transforms
from PIL import Image
import json
import pickle
import matplotlib.pyplot as plt


class Dataset_gan(data.Dataset):

    def __init__(self, file):
        self.file_t1 = np.load(file)
        file_t1ce = file.replace('t1', 't1ce')
        file_t2 = file.replace('t1', 't2')
        file_t1t2 = file.replace('t1', 't1+t2')
        file_t1t1c = file.replace('t1', 't1+t1c')
        file_t2t1c = file.replace('t1', 't2+t1c')
        file_label = file.replace('t1', 'label')
        self.file_t1ce = np.load(file_t1ce)
        self.file_t2 = np.load(file_t2)
        self.file_t1t2 = np.load(file_t1t2)
        self.file_t1t1c = np.load(file_t1t1c)
        self.file_t2t1c = np.load(file_t2t1c)
        self.file_label = np.load(file_label)

    def __getitem__(self, index):
        t1 = self.file_t1[index][np.newaxis, :]
        t1ce = self.file_t1ce[index][np.newaxis, :]
        t2 = self.file_t2[index][np.newaxis, :]
        t1t2 = self.file_t1t2[index][np.newaxis, :]
        t1t1c = self.file_t1t1c[index][np.newaxis, :]
        t2t1c = self.file_t2t1c[index][np.newaxis, :]
        t1 = (t1 - 0.5) / 0.5
        t1ce = (t1ce - 0.5) / 0.5
        t2 = (t2 - 0.5) / 0.5
        t1t2 = (t1t2 - 0.5) / 0.5
        t2t1c = (t2t1c - 0.5) / 0.5
        t1t1c = (t1t1c - 0.5) / 0.5
        label = self.file_label[index]
        return t1, t1ce, t2, t1t2, t1t1c, t2t1c, label

    def __len__(self):
        return int(len(self.file_t1))


class Dataset_gan_test(data.Dataset):
    def __init__(self, file):
        self.file_t1 = np.load(file)
        file_t1ce = file.replace('t1', 't1ce')
        file_t2 = file.replace('t1', 't2')
        file_label = file.replace('t1', 'label')
        self.file_t1ce = np.load(file_t1ce)
        self.file_t2 = np.load(file_t2)
        self.file_label = np.load(file_label)

    def __getitem__(self, index):
        t1 = self.file_t1[index][np.newaxis, :]
        t1ce = self.file_t1ce[index][np.newaxis, :]
        t2 = self.file_t2[index][np.newaxis, :]
        t1 = (t1 - 0.5) / 0.5
        t1ce = (t1ce - 0.5) / 0.5
        t2 = (t2 - 0.5) / 0.5
        label = self.file_label[index]
        return t1, t1ce, t2, label

    def __len__(self):
        return int(len(self.file_t1))


