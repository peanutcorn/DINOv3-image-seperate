"""동결 백본의 특징 추출과 메타데이터가 일치할 때만 재사용하는 캐시."""

import time
from pathlib import Path

import torch
from torch.utils.data import TensorDataset
from tqdm import tqdm

from src.utils import fingerprint, synchronize


def extract_features(model, loader, device, cache_dir, metadata):
    """(특징 데이터셋, 최초 추출 시간[초], 캐시 사용 여부)를 반환한다.

    캐시 파일 이름은 metadata 의 해시이며, 저장된 metadata 가 완전히 같을 때만
    재사용한다. 캐시를 쓰더라도 최초 추출에 걸린 시간을 그대로 돌려준다.
    """
    path = Path(cache_dir) / (fingerprint(metadata) + ".pt")
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["metadata"] == metadata:
            return (
                TensorDataset(saved["features"], saved["labels"]),
                saved["seconds"],
                True,
            )

    model.eval()
    features, labels = [], []
    synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for images, targets in tqdm(loader, desc="Extract features", leave=False):
            features.append(model(images.to(device)).cpu())
            labels.append(targets.cpu())
    synchronize(device)
    seconds = time.perf_counter() - started

    saved = dict(
        features=torch.cat(features),
        labels=torch.cat(labels),
        metadata=metadata,
        seconds=seconds,
    )
    # 임시 파일에 먼저 쓰고 교체해, 중단되어도 깨진 캐시가 남지 않게 한다.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(saved, temporary)
    temporary.replace(path)
    return TensorDataset(saved["features"], saved["labels"]), seconds, False
