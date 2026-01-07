import json
import os

import pandas as pd
from PIL import Image
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
import config
import utils

"""

构建 dataset 和 dataLoader

"""


class ImageDataset(Dataset):

    def __init__(self, image_path, rawFolder, transform=None):

        self.images = pd.read_json(image_path, lines=True, orient='records').to_dict(orient='records')
        self.transform = transform
        self.fileFolder = os.listdir(rawFolder)
        self.rawFolder = rawFolder

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        file = self.fileFolder[idx]

        target = self.images[idx].get("target", None)

        length = self.images[idx].get("length", None)

        image = Image.open(os.path.join(self.rawFolder, file)).convert('RGB')

        target = torch.tensor(target,dtype=torch.long)

        if self.transform:
            image = self.transform(image)

        return image, target,length


def padSequence(batch):
    """
        只填充标签，其他不变
    """
    img_tensors, target_tensors,lengths = zip(*batch)
    target_tensors = pad_sequence(target_tensors,
                                  batch_first=True,
                                  padding_value=config.PADDING)
    input_tensors = torch.stack(img_tensors,dim=0)
    return input_tensors,target_tensors,lengths


def get_dataloader(train=True):

    if train is not None:
        path = config.PROCESSED_DATA_DIR / ('train.jsonl' if train else 'valid.jsonl')

        rawFile = config.folder_path_train if train else config.folder_path_valid
    else:
        path = config.PROCESSED_DATA_DIR / 'test.jsonl'

        rawFile = config.folder_path_test

    dataset = ImageDataset(image_path=path,
                           rawFolder=rawFile,
                           transform=utils.get_transform())

    dataloader = DataLoader(dataset=dataset,
                            batch_size= config.BATCH_SIZE,
                            shuffle=True,
                            collate_fn=padSequence)

    return dataloader


def get_labels():
    if os.path.isfile('baseLabel.json'):
        with open(r"baseLabel.json","r",encoding="utf-8") as f:
            baseLabel = json.load(f)
        return baseLabel



