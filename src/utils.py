"""재현성, 설정 파일, 실행 장치 관련 공용 함수."""

import hashlib
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def seed_everything(seed):
    """Python·NumPy·PyTorch 난수를 고정하고 결정적 연산만 사용하도록 설정한다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def read_config(path):
    """실험 설정 YAML 파일을 읽어 dict로 반환한다."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def fingerprint(value):
    """JSON으로 표현 가능한 값의 안정적인 SHA-256 해시 (캐시 키·분할 ID 용)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save_json(path, value):
    """사람이 읽기 쉬운 JSON으로 저장한다. 상위 폴더가 없으면 만든다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def synchronize(device):
    """시간 측정 전후로 CUDA 비동기 작업이 끝날 때까지 기다린다."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def hardware_name(device):
    """결과 기록용 하드웨어 이름 (GPU 모델명 또는 CPU 이름)."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor()


def resolve_device(name):
    """cpu / cuda / auto 를 검증해 torch.device로 바꾼다.

    GPU를 요청했는데 사용할 수 없으면 CPU로 몰래 바꾸지 않고 오류를 낸다.
    """
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu, cuda or auto")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "NVIDIA GPU is unavailable to this Python environment. "
            "Use .venv\\Scripts\\python.exe and install CUDA-enabled PyTorch "
            "as described in README.md. Check nvidia-smi for the GPU driver."
        )
    return torch.device(name)


def select_device(setting):
    """실행 장치를 정한다.

    setting 이 "prompt" 이면 1=CPU, 2=NVIDIA GPU 를 입력받고,
    그 외(cpu/cuda/auto)는 메뉴 없이 바로 검증한다.
    """
    if setting != "prompt":
        return str(resolve_device(setting))
    print("Select execution device:\n  1: CPU\n  2: NVIDIA GPU", flush=True)
    while True:
        try:
            choice = input("Enter 1 or 2: ").strip()
        except EOFError as error:
            raise RuntimeError(
                "No device selection received. Enter 1 or 2 in a terminal, "
                "or pass --device cpu / --device cuda."
            ) from error
        if choice not in {"1", "2"}:
            print("Please enter 1 or 2.", flush=True)
            continue
        try:
            return str(resolve_device("cpu" if choice == "1" else "cuda"))
        except RuntimeError as error:
            # GPU를 쓸 수 없으면 이유를 보여 주고 다시 선택받는다.
            print(f"{error}\nSelect 1 to use CPU, or Ctrl+C to exit.", flush=True)
