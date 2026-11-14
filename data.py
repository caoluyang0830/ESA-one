# random


import pickle
import util
import os
import torch
import numpy as np

from torch.utils.data import Dataset

from scipy import ndimage
import random

from skimage import transform as sk_trans
from scipy.ndimage import rotate, zoom


class trainSet(Dataset):
    def __init__(self, data_root, split='train', args=None,
                 random_crop=None, resize=None, augment_s=True, augment_t=True, transform=None):
        self.args = args
        self.data_root = data_root
        self.split = split
        self.transform = transform
        self.folder_list = [(data_root + '/' + f) for f in os.listdir(data_root)]
        random.shuffle(self.folder_list)

        self.file_len = len(self.folder_list)

        self.random_crop = random_crop
        self.augment_s = augment_s
        self.augment_t = augment_t

    def __getitem__(self, index):
        volumepath = self.folder_list[index]
        slice_list = [(volumepath + '/' + f) for f in os.listdir(volumepath)]
        slice_list.sort()

        def getAVol(slice_list):
            id = random.randint(0, len(slice_list) - self.args.hr_slice_patch)
            volume = []
            for i in range(self.args.hr_slice_patch):
                with open(slice_list[id + i], 'rb') as _f: img = pickle.load(_f)
                volume.append(img['image'])
                # img = np.load(slice_list[id+i])
                # volume.append(img)

            volume = np.array(volume, dtype=np.float32).transpose(1, 2, 0)
            volume = util.normalize(volume)  # [0-4095]->[0-1]
            if random.random() >= 0.5:
                volume = volume[:, ::-1, :].copy()
            if random.random() >= 0.5:
                volume = volume[::-1, :, :].copy()

            volume = util.crop_center(volume, 256, 256)  # [256,256,7]
            volume = torch.from_numpy(volume)
            return volume

        volume = []
        for i in range(self.args.one_batch_n_sample):
            volume.append(getAVol(slice_list))
        volume = torch.stack(volume, 0)
        if self.split == "train":
            volume = self.transform((np.transpose(volume, (0, 3, 1, 2))))
            return np.transpose(volume, (0, 2, 3, 1))
        else:
            return volume

    def __len__(self):
        return self.file_len


class testSet(Dataset):
    def __init__(self, data_root):
        self.data_root = data_root
        self.trainlist = [(data_root + '/' + f) for f in os.listdir(data_root)]

        self.file_len = len(self.trainlist)

    def __getitem__(self, index):
        volumepath = self.trainlist[index]
        with open(volumepath, 'rb') as _f: volumeIn = pickle.load(_f)
        volumeIn = volumeIn['image']  # [h,w,s] [0,4095]
        volumeIn = util.crop_center(volumeIn, 256, 256)
        volumeIn = util.normalize(volumeIn).astype(np.float32)
        volumeIn = torch.from_numpy(volumeIn)  # w,h,s

        name = volumepath.split('/')[-1].split('.')[0]
        return name, volumeIn  # [h,w,slice]

    def __len__(self):
        return self.file_len


def random_rot_flip(image):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    return image


def random_rotate(image):
    angle = np.random.randint(-20, 20)
    rotated_image = np.empty_like(image)

    for i in range(image.shape[1]):  # Iterate over channels
        rotated_image[0, i] = ndimage.rotate(image[0, i], angle, order=0, reshape=False)

    return rotated_image


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image = sample

        if random.random() > 0.5:
            image = random_rot_flip(image)
        elif random.random() > 0.5:
            image = random_rotate(image)
        x, y = image.shape
        image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=0)

        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)

        return image


class Resize(object):

    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image = sample
        (w, h, d) = image.shape
        image = sk_trans.resize(image, self.output_size, order=1, mode='constant', cval=0)

        return image


class RandomCrop(object):
    """
    Crop randomly the image in a sample
    Args:
    output_size (int): Desired output size
    """

    def __init__(self, output_size, with_sdf=False):
        self.output_size = output_size
        self.with_sdf = with_sdf

    def __call__(self, sample):
        image = sample

        # pad the sample if necessary
        if image.shape[0] <= self.output_size[0] or image.shape[1] <= self.output_size[1] or image.shape[2] <= \
                self.output_size[2]:
            pw = max((self.output_size[0] - image.shape[0]) // 2 + 3, 0)
            ph = max((self.output_size[1] - image.shape[1]) // 2 + 3, 0)
            pd = max((self.output_size[2] - image.shape[2]) // 2 + 3, 0)
            image = np.pad(image, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)

        (w, h, d) = image.shape

        w1 = np.random.randint(0, w - self.output_size[0])
        h1 = np.random.randint(0, h - self.output_size[1])
        d1 = np.random.randint(0, d - self.output_size[2])

        image = image[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
        return image


class RandomRotFlip(object):
    """
    Crop randomly flip the dataset in a sample
    Args:
    output_size (int): Desired output size
    """

    def __call__(self, sample):
        image = sample
        image = random_rot_flip(image)

        return image


class RandomRot(object):
    """
    Crop randomly flip the dataset in a sample
    Args:
    output_size (int): Desired output size
    """

    def __call__(self, sample):
        image = sample
        image = random_rotate(image)

        return image


class RandomNoise(object):
    def __init__(self, mu=0, sigma=0.1):
        self.mu = mu
        self.sigma = sigma

    def __call__(self, sample):
        image = np.asarray(sample)
        # Generate noise with the same spatial dimensions and channel count
        noise = np.clip(self.sigma * np.random.randn(*image.shape), -2 * self.sigma, 2 * self.sigma)
        noise += self.mu
        image += noise
        return image


class ContrastEnhancer(object):

    def __init__(self, contrast_factor=1.5):
        self.contrast_factor = contrast_factor

    def __call__(self, sample):
        image = sample
        # Normalize the image to [0, 1]
        image = (image - image.min()) / (image.max() - image.min())

        # Adjust contrast using a power function
        enhanced_image = image ** self.contrast_factor

        return enhanced_image

