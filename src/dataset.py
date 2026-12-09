"""CIFAR-10 로딩과 클래스 균형을 맞춘 분할·중첩(nested) 부분집합 생성."""

import numpy as np
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10

CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
NUM_CLASSES = len(CLASSES)


def split_indices(labels, validation_fraction, seed):
    """공식 training 데이터만으로 클래스별 층화 train / validation 인덱스를 만든다."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        count = max(1, int(len(indices) * validation_fraction))
        if count >= len(indices):
            raise ValueError(
                "Each class needs at least one train and validation sample"
            )
        validation.extend(indices[:count].tolist())
        train.extend(indices[count:].tolist())
    return train, validation


def nested_indices(labels, train_indices, ratio, seed):
    """클래스별 고정 순열의 앞부분(prefix)을 ratio 만큼 고른다.

    같은 seed 라면 작은 비율의 집합이 항상 큰 비율의 집합에 포함된다.
    """
    if not 0 < ratio <= 1:
        raise ValueError("ratio must be in (0, 1]")
    labels = np.asarray(labels)
    indices = np.asarray(train_indices, dtype=int)
    rng = np.random.default_rng(seed)
    selected = []
    for label in np.unique(labels[indices]):
        group = rng.permutation(indices[labels[indices] == label])
        selected.extend(group[: max(1, int(len(group) * ratio))].tolist())
    return selected


class ImageSubset(Dataset):
    """원본 데이터셋의 고정 인덱스에 모델별 전처리를 적용하는 Dataset."""

    def __init__(self, dataset, indices, transform):
        self.dataset, self.indices, self.transform = dataset, list(indices), transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.dataset[self.indices[index]]
        return self.transform(image), label


def load_cifar(data_dir, download):
    """공식 CIFAR-10 training / test 데이터셋을 불러온다."""
    return (
        CIFAR10(data_dir, train=True, download=download),
        CIFAR10(data_dir, train=False, download=download),
    )
