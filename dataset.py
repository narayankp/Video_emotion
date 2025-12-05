# src/dataset.py
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import os
import pandas as pd
from torchvision import transforms


class FER2013Dataset(Dataset):
    """
    Dataset class for FER2013 CSV dataset.
    Each row contains 'emotion', 'pixels', and 'Usage'.
    """
    def __init__(self, csv_path, transform=None):
        df = pd.read_csv(csv_path)
        # FER2013: columns -> emotion, pixels, Usage
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Convert pixel string to 48x48 grayscale image
        pixels = np.fromstring(row['pixels'], sep=' ', dtype=np.uint8)
        img = Image.fromarray(pixels.reshape(48, 48))
        img = img.convert('RGB')

        if self.transform:
            img = self.transform(img)

        label = int(row['emotion'])
        return img, label


class ImageFolderDataset(Dataset):
    """
    Dataset for custom folder-structured images.
    Example folder format:
        root/
            happy/
                img1.jpg
                img2.jpg
            sad/
                img3.jpg
                img4.jpg
    """
    def __init__(self, root_dir, labels_map=None, transform=None):
        self.samples = []
        self.transform = transform

        # Loop through each class folder
        for label in sorted(os.listdir(root_dir)):
            p = os.path.join(root_dir, label)
            if not os.path.isdir(p):
                continue
            for fn in os.listdir(p):
                if fn.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(p, fn), label))

        # Optional label mapping
        self.labels = sorted(list({l for _, l in self.samples})) if labels_map is None else labels_map
        self.lab2idx = {l: i for i, l in enumerate(self.labels)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')

        if self.transform:
            img = self.transform(img)

        return img, self.lab2idx[label]
