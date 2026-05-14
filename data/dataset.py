import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


def remap_labels(mask: np.ndarray) -> np.ndarray:
    """
    Remap GalaxEye 4-class labels to binary.
      0 (Background) -> 0  No-Change
      1 (Intact)     -> 0  No-Change
      2 (Damaged)    -> 1  Change
      3 (Destroyed)  -> 1  Change
    """
    if mask.ndim == 3:
        mask = mask[..., 0]
    binary = np.zeros_like(mask, dtype=np.uint8)
    binary[mask >= 2] = 1
    return binary


def get_transforms(split: str, image_size: int = 256):
    if split == "train":
        return A.Compose(
            [
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.4),
                A.OneOf([
                    A.GridDistortion(p=1.0),
                    A.ElasticTransform(p=1.0),
                ], p=0.2),
                ToTensorV2(),
            ],
            additional_targets={"image2": "image", "mask": "mask"},
        )
    else:
        return A.Compose(
            [
                A.Resize(image_size, image_size),
                ToTensorV2(),
            ],
            additional_targets={"image2": "image", "mask": "mask"},
        )


class EOSARDataset(Dataset):
    """
    Dataset for EO-SAR binary change detection.

    Directory structure expected:
        root/
          train/
            pre-event/   *.png / *.tif
            post-event/  *.png / *.tif
            target/      *.png / *.tif
          val/  ...
          test/ ...

    Each pre/post image is loaded as:
        - EO channels  : RGB  (3 ch) from the image file
        - SAR channel  : if the image has a 4th channel it is used;
                         otherwise a grayscale conversion of the image
                         is used as a proxy SAR channel.

    Concatenation: pre  = [EO_pre  (3ch) | SAR_pre  (1ch)] -> 4ch
                   post = [EO_post (3ch) | SAR_post (1ch)] -> 4ch
    """

    def __init__(self, root: str, split: str, image_size: int = 256):
        assert split in ("train", "val", "test"), f"Invalid split: {split}"
        self.split = split
        self.image_size = image_size
        self.transform = get_transforms(split, image_size)

        split_dir = os.path.join(root, split)
        pre_dir    = os.path.join(split_dir, "pre-event")
        post_dir   = os.path.join(split_dir, "post-event")
        target_dir = os.path.join(split_dir, "target")

        exts = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}
        filenames = sorted(
            f for f in os.listdir(pre_dir)
            if os.path.splitext(f)[1].lower() in exts
        )

        self.samples = []
        for fname in filenames:
            pre_path    = os.path.join(pre_dir,    fname)
            post_path   = os.path.join(post_dir,   fname)
            target_path = os.path.join(target_dir, fname)
            if os.path.exists(post_path) and os.path.exists(target_path):
                self.samples.append((pre_path, post_path, target_path))

        print(f"[EOSARDataset] {split}: {len(self.samples)} samples found.")

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _load_image(path: str) -> np.ndarray:
        """Load image and return float32 array normalised to [0, 1]."""
        img = Image.open(path)
        arr = np.array(img, dtype=np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
        return arr

    @staticmethod
    def _split_eo_sar(arr: np.ndarray):
        """
        Split a loaded image array into EO (3ch) and SAR (1ch).
        If the image has >= 4 channels, channel 3 is used as SAR.
        Otherwise a luminance channel is used as SAR proxy.
        """
        if arr.ndim == 2:
            # Grayscale: replicate to 3ch EO, same as SAR
            eo  = np.stack([arr, arr, arr], axis=-1)
            sar = arr[..., np.newaxis]
        elif arr.shape[-1] >= 4:
            eo  = arr[..., :3]
            sar = arr[..., 3:4]
        else:  # 3-channel RGB
            eo  = arr[..., :3]
            sar = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])[..., np.newaxis]
        return eo.astype(np.float32), sar.astype(np.float32)

    def __getitem__(self, idx):
        pre_path, post_path, target_path = self.samples[idx]

        pre_arr  = self._load_image(pre_path)
        post_arr = self._load_image(post_path)
        mask_arr = np.array(Image.open(target_path), dtype=np.uint8)

        # Remap 4-class -> binary
        mask_arr = remap_labels(mask_arr)

        eo_pre,  sar_pre  = self._split_eo_sar(pre_arr)
        eo_post, sar_post = self._split_eo_sar(post_arr)

        # Concatenate: 4-channel pre and post
        pre_concat  = np.concatenate([eo_pre,  sar_pre],  axis=-1)  # H W 4
        post_concat = np.concatenate([eo_post, sar_post], axis=-1)  # H W 4

        transformed = self.transform(
            image=pre_concat,
            image2=post_concat,
            mask=mask_arr,
        )

        pre_tensor  = transformed["image"].float()   # 4 H W
        post_tensor = transformed["image2"].float()  # 4 H W
        mask_tensor = transformed["mask"].long()     # H W

        return pre_tensor, post_tensor, mask_tensor, os.path.basename(pre_path)