"""Run reproducible CIFAR-10 transfer-learning experiments.

CIFAR-10 소량 라벨 환경에서 세 가지 전이학습 방식을 비교한다.
  - resnet18_frozen   : ResNet18 동결 특징 + Linear head
  - dinov3_frozen     : DINOv3-S 동결 CLS 특징 + Linear head
  - resnet18_finetune : ResNet18 일부 계층 fine-tuning
"""

# ruff: noqa: E402 -- torch import 전에 CUDA 결정성·캐시 경로 환경 변수를 먼저 설정한다.
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import importlib.metadata
import platform
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
# HF 로그인 토큰 위치(HF_HOME)는 건드리지 않고, 모델 파일 다운로드 위치만 바꾼다.
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "cache" / "huggingface" / "hub"))

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from scripts.compare_results import compare
from src.dataset import (
    NUM_CLASSES,
    ImageSubset,
    load_cifar,
    nested_indices,
    split_indices,
)
from src.evaluate import evaluate
from src.features import extract_features
from src.models import build_dino, build_resnet, trainable_parameters
from src.train import fit
from src.utils import (
    fingerprint,
    hardware_name,
    read_config,
    resolve_device,
    save_json,
    seed_everything,
    select_device,
)

MODELS = {"resnet18_frozen", "dinov3_frozen", "resnet18_finetune"}
DINO = "dinov3_frozen"
SPLITS = ("train", "validation", "test")
LOGGED_PACKAGES = [
    "torch",
    "torchvision",
    "transformers",
    "numpy",
    "pandas",
    "scikit-learn",
]

# Smoke test: 실제 데이터·가중치로 파이프라인만 빠르게 확인하는 설정
SMOKE_OVERRIDES = dict(epochs=1, batch_size=10, num_workers=0, ratios=[0.1], seeds=[42])
SMOKE_SAMPLES = dict(train_pool=100, validation=20, test=20)


# ---------------------------------------------------------------------------
# 설정 · 출력 폴더 준비
# ---------------------------------------------------------------------------


def prepare_config(config, smoke):
    """smoke 설정을 덮어쓰고 값의 유효성을 검사한 새 설정 dict 를 반환한다."""
    config = dict(config)
    if smoke:
        config.update(SMOKE_OVERRIDES)
    if config["epochs"] < 1 or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("epochs must be positive and seeds must be distinct")
    if not config["models"] or not set(config["models"]) <= MODELS:
        raise ValueError(f"models must be selected from {MODELS}")
    if not all(0 < ratio <= 1 for ratio in config["ratios"]):
        raise ValueError("ratios must be in (0, 1]")
    return config


def create_output_dir(config, device, smoke):
    """results/<실행시각>[_smoke]/ 를 만들고 설정·환경 정보를 기록한다."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ("_smoke" if smoke else "")
    output = ROOT / config["output_dir"] / stamp
    output.mkdir(parents=True)
    save_json(output / "config.json", dict(config, smoke=smoke))
    save_json(
        output / "environment.json",
        dict(
            python=platform.python_version(),
            device=str(device),
            hardware=hardware_name(device),
            cpu_threads=config["cpu_threads"],
            versions={
                name: importlib.metadata.version(name) for name in LOGGED_PACKAGES
            },
        ),
    )
    return output


def make_splits(train_data, test_data, config, smoke):
    """고정된 train / validation / test 인덱스를 만든다 (smoke 는 아주 작은 부분집합)."""
    seed = config["split_seed"]
    train, validation = split_indices(
        train_data.targets, config["validation_fraction"], seed
    )
    test = list(range(len(test_data)))
    if smoke:
        train = nested_indices(
            train_data.targets, train, SMOKE_SAMPLES["train_pool"] / len(train), seed
        )
        validation = nested_indices(
            train_data.targets,
            validation,
            SMOKE_SAMPLES["validation"] / len(validation),
            seed,
        )
        test = nested_indices(
            test_data.targets, test, SMOKE_SAMPLES["test"] / len(test), seed
        )
    return train, validation, test


def make_loader(dataset, config, shuffle=False, seed=42):
    """seed 가 고정된 DataLoader (Windows·CPU 에서도 안전하도록 num_workers 는 설정값 사용)."""
    return DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=shuffle,
        num_workers=config["num_workers"],
        generator=torch.Generator().manual_seed(seed),
    )


# ---------------------------------------------------------------------------
# 백본 · 특징 추출
# ---------------------------------------------------------------------------


def weights_name(name, config):
    """결과·캐시에 기록할 사전학습 가중치 이름."""
    return config["dinov3_id"] if name == DINO else "IMAGENET1K_V1"


def load_backbone(name, config):
    """(모델, 전처리, 특징 차원)을 반환한다."""
    if name == DINO:
        return build_dino(config["dinov3_id"], config["dinov3_revision"])
    return build_resnet(
        frozen=name.endswith("_frozen"), layers=config["finetune_layers"]
    )


def resolved_revision_of(model):
    """DINOv3 처럼 HF 모델이면 실제로 받은 커밋 해시, 아니면 None."""
    config = getattr(getattr(model, "backbone", None), "config", None)
    return getattr(config, "_commit_hash", None)


def feature_cache_metadata(name, split, dataset, transform, revision, config, device):
    """특징 캐시 키. 이 값 중 하나라도 바뀌면 캐시를 다시 만든다.

    주의: 값을 바꾸면 기존 cache/ 의 특징 파일을 재사용하지 못한다.
    """
    is_dino = name == DINO
    return dict(
        schema=1,
        model=name,
        weights=weights_name(name, config),
        revision=(revision or config["dinov3_revision"]) if is_dino else None,
        transformers=importlib.metadata.version("transformers") if is_dino else None,
        transform=str(transform),
        split=split,
        indices=dataset.indices,
        labels=[dataset.dataset.targets[i] for i in dataset.indices],
        dataset="CIFAR10",
        device=str(device),
        hardware=hardware_name(device),
        cpu_threads=config["cpu_threads"],
        torch=str(torch.__version__),
        torchvision=importlib.metadata.version("torchvision"),
    )


def extract_all_features(name, model, datasets, transform, revision, config, device):
    """train/validation/test 이미지를 동결 특징으로 바꾼다.

    반환값: (특징 데이터셋 3개, 전체 추출 시간, train 추출 시간, 모두 캐시 사용 여부)
    """
    feature_sets, total_seconds, train_seconds, hits = [], 0.0, 0.0, []
    for split, dataset in zip(SPLITS, datasets):
        metadata = feature_cache_metadata(
            name, split, dataset, transform, revision, config, device
        )
        features, seconds, hit = extract_features(
            model,
            make_loader(dataset, config),
            device,
            ROOT / config["cache_dir"],
            metadata,
        )
        feature_sets.append(features)
        total_seconds += seconds
        if split == "train":
            train_seconds = seconds
        hits.append(hit)
    return feature_sets, total_seconds, train_seconds, all(hits)


# ---------------------------------------------------------------------------
# 학습 · 평가 (모델 × seed × 비율 한 조건)
# ---------------------------------------------------------------------------


def build_classifier(name, feature_size, config, device):
    """학습할 모델과 학습률. Frozen 은 Linear head, fine-tuning 은 ResNet18 전체."""
    if name.endswith("_frozen"):
        return nn.Linear(feature_size, NUM_CLASSES).to(device), config["linear_lr"]
    model, _, _ = build_resnet(frozen=False, layers=config["finetune_layers"])
    return model.to(device), config["finetune_lr"]


def save_checkpoint(path, classifier, name, feature_size, config, revision):
    """validation 기준 최적 가중치를 CPU 텐서로 저장한다 (weights_only 로 다시 읽기 가능)."""
    torch.save(
        dict(
            state_dict={k: v.cpu() for k, v in classifier.state_dict().items()},
            model=name,
            feature_size=feature_size,
            config=config,
            revision=revision,
        ),
        path,
    )


# ---------------------------------------------------------------------------
# 전체 실험
# ---------------------------------------------------------------------------


def run(config, smoke=False):
    """선택한 모델 × seed × 비율 실험을 실행하고 새 결과 폴더 경로를 반환한다."""
    config = prepare_config(config, smoke)
    torch.set_num_threads(config["cpu_threads"])
    device = resolve_device(config["device"])
    config["device"] = str(device)
    suffix = f" ({hardware_name(device)})" if device.type == "cuda" else ""
    print(f"Execution device: {device}{suffix}", flush=True)

    output = create_output_dir(config, device, smoke)
    print(f"Results: {output}", flush=True)

    train_data, test_data = load_cifar(ROOT / config["data_dir"], config["download"])
    train_indices, val_indices, test_indices = make_splits(
        train_data, test_data, config, smoke
    )
    save_json(
        output / "splits.json",
        dict(train=train_indices, validation=val_indices, test=test_indices),
    )
    split_id = fingerprint(
        dict(train=train_indices, val=val_indices, test=test_indices)
    )
    # 원본 이미지 인덱스 -> train pool 내 위치 (특징 데이터셋에서 부분집합을 고를 때 사용)
    positions = {index: position for position, index in enumerate(train_indices)}

    rows, failures = [], []
    for name in config["models"]:
        frozen = name.endswith("_frozen")
        seed_everything(config["seeds"][0])

        # 1) 백본 로딩: DINOv3 만 인증 실패 등을 기록하고 건너뛴다.
        try:
            model, transform, size = load_backbone(name, config)
        except (OSError, RuntimeError, ImportError, ValueError) as error:
            if name != DINO:
                raise
            failures.append(dict(model=name, stage="load", reason=str(error)))
            save_json(output / "failures.json", failures)
            print(
                f"DINOv3 skipped: {error}\n"
                f"Visit https://huggingface.co/{config['dinov3_id']}, "
                "accept access/license terms,\n"
                "then set HF_TOKEN or run hf auth login. "
                "Install requirements.txt if the API is unavailable.",
                flush=True,
            )
            continue
        model = model.to(device)
        revision = resolved_revision_of(model)
        save_json(
            output / f"{name}_backbone.json",
            dict(
                transform=str(transform),
                weights=weights_name(name, config),
                revision=revision,
                feature_size=size,
            ),
        )

        # 2) 데이터 준비: Frozen 모델은 특징을 한 번만 추출해 모든 seed·비율에서 재사용
        datasets = [
            ImageSubset(train_data, train_indices, transform),
            ImageSubset(train_data, val_indices, transform),
            ImageSubset(test_data, test_indices, transform),
        ]
        feature_seconds, train_feature_seconds, cache_hit = 0.0, 0.0, False
        if frozen:
            datasets, feature_seconds, train_feature_seconds, cache_hit = (
                extract_all_features(
                    name, model, datasets, transform, revision, config, device
                )
            )

        # 3) seed × 비율 별 학습 및 test 평가
        for seed in config["seeds"]:
            for ratio in config["ratios"]:
                seed_everything(seed)
                selected = nested_indices(
                    train_data.targets, train_indices, ratio, seed
                )
                training_data = Subset(datasets[0], [positions[i] for i in selected])
                run_dir = output / f"{name}_seed{seed}_ratio{ratio:g}"
                run_dir.mkdir()
                save_json(run_dir / "train_indices.json", selected)

                classifier, lr = build_classifier(name, size, config, device)
                print(
                    f"{name}, seed={seed}, ratio={ratio}, train={len(selected)}",
                    flush=True,
                )
                seconds, history = fit(
                    classifier,
                    make_loader(training_data, config, shuffle=True, seed=seed),
                    make_loader(datasets[1], config),
                    device,
                    config["epochs"],
                    lr,
                    config["weight_decay"],
                    config["patience"],
                )
                save_json(run_dir / "history.json", history)
                save_checkpoint(
                    run_dir / "best_model.pt", classifier, name, size, config, revision
                )
                metrics = evaluate(
                    classifier, make_loader(datasets[2], config), device, run_dir
                )

                row = dict(
                    model=name,
                    seed=seed,
                    ratio=ratio,
                    smoke=smoke,
                    train_samples=len(selected),
                    validation_samples=len(val_indices),
                    test_samples=len(test_indices),
                    split_id=split_id,
                    trainable_parameters=trainable_parameters(classifier),
                    epochs=len(history),
                    feature_extraction_seconds=feature_seconds,
                    train_feature_seconds=train_feature_seconds,
                    linear_training_seconds=seconds if frozen else 0.0,
                    finetuning_seconds=0.0 if frozen else seconds,
                    training_seconds=seconds,
                    total_compute_seconds=seconds + feature_seconds,
                    cache_hit=cache_hit,
                    **metrics,
                )
                rows.append(row)
                # 중간에 중단되어도 완료된 조건까지는 남도록 매번 CSV 를 갱신
                pd.DataFrame(rows).to_csv(output / "results.csv", index=False)
                save_json(run_dir / "metrics.json", row)
        del model, datasets  # 다음 모델 전에 GPU/CPU 메모리 해제

    save_json(output / "failures.json", failures)
    if not rows:
        raise RuntimeError(f"No experiments completed. See {output / 'failures.json'}")
    compare(output / "results.csv")
    return output


def main():
    """명령행 옵션으로 YAML 설정 일부를 덮어써 실험을 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Real CIFAR-10/pretrained weights; selected device, 1 epoch, 10 train/20 val/20 test",
    )
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--ratios", nargs="+", type=float)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "auto"],
        help="Skip the input menu and use the specified device",
    )
    args = parser.parse_args()

    config = read_config(args.config)
    for key in ["models", "seeds", "ratios"]:
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    try:
        config["device"] = select_device(args.device or config.get("device", "prompt"))
        run(config, args.smoke)
    except KeyboardInterrupt:
        print("Experiment interrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Experiment failed ({type(error).__name__}): {error}", file=sys.stderr)
        print(
            "Check dependencies, data/model download access and available memory.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
