import torch
import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# CHANGED: only image files are loaded, so non-image files in the folder
# (e.g. crop_manifest.json in style_transfer_512) no longer crash the loader.
IMG_EXTS = ('.png', '.jpg', '.jpeg', '.webp')


class DataFromDir(Dataset):
    def __init__(self, path, transform):
        # CHANGED: was os.listdir(path) for both lists; now filtered to IMG_EXTS and sorted.
        self.image_list = sorted(f for f in os.listdir(path) if f.lower().endswith(IMG_EXTS))
        self.label_list = self.image_list
        self.dir = path
        self.trans = transform

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        # CHANGED: added .convert('RGB') so RGBA / grayscale / palette images become 3-channel.
        img = self.trans(Image.open(os.path.join(self.dir, self.image_list[idx])).convert('RGB'))
        label = self.label_list[idx]
        return img, label  


def set_loader(opt):
    trans = transforms.Compose([
        transforms.Resize((opt.size, opt.size)),
        transforms.ToTensor(),
    ])

    dataset = DataFromDir(opt.data_folder, transform=trans)
    sampler = None
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=opt.batch_size, shuffle=(sampler is None),
        num_workers=opt.num_workers, pin_memory=True, sampler=sampler)

    return dataloader
