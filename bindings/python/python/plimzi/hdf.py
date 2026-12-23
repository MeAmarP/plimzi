"""Read and write one /image dataset in a trusted HDF5 file."""

from math import prod

import h5py
import numpy as np


def save(path, data: bytes, width: int, height: int, *, rgb=False):
    """Create a new file with packed uint8 grayscale or RGB pixels."""
    shape = (height, width, 3) if rgb else (height, width)
    if min(shape) <= 0 or len(data) != prod(shape):
        raise ValueError("expected positive dimensions and exact packed byte count")
    array = np.frombuffer(data, dtype=np.uint8).reshape(shape)
    with h5py.File(path, "x") as file:
        file.create_dataset("image", data=array)


def load(path, *, max_bytes: int):
    """Return (data, width, height, channels), limiting uncompressed pixel bytes."""
    if not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("expected a positive integer pixel byte limit")
    with h5py.File(path, "r") as file:
        image = file.get("image")
        if not isinstance(image, h5py.Dataset) or image.dtype != np.uint8:
            raise ValueError("expected a uint8 dataset named image")
        shape = image.shape
        if not shape or (len(shape) != 2 and shape[2:] != (3,)):
            raise ValueError("expected H by W or H by W by 3")
        if min(shape) <= 0 or prod(shape) > max_bytes:
            raise ValueError("empty image or pixel byte limit exceeded")
        height, width, *tail = shape
        return image[...].tobytes(), width, height, tail[0] if tail else 1
