"""Aggregate one experiment run and plot actual measured results.

한 번의 실험 실행(results.csv)을 모델·비율별로 집계하고 비교 그래프를 만든다.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없이 파일로만 그림 저장
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# 집계할 지표 (평균·표본 표준편차)
METRICS = [
    "accuracy",
    "macro_f1",
    "training_seconds",
    "total_compute_seconds",
    "feature_extraction_seconds",
    "linear_training_seconds",
    "finetuning_seconds",
    "trainable_parameters",
]
# 그래프로 그릴 지표와 y축 이름
PLOTS = [
    ("accuracy", "Test accuracy"),
    ("macro_f1", "Test macro F1"),
    ("training_seconds", "Head training / fine-tuning time (s)"),
    ("total_compute_seconds", "Training + original feature extraction time (s)"),
]
# 한 실행 안에서 반드시 같아야 하는 조건 (섞여 있으면 비교 불가)
CONSISTENT_COLUMNS = ["smoke", "split_id", "validation_samples", "test_samples"]


def _check_consistency(frame):
    """중복 실험 행이나 서로 다른 조건이 섞인 결과를 거부한다."""
    if frame.duplicated(["model", "seed", "ratio"]).any():
        raise ValueError(
            "Duplicate model/seed/ratio rows cannot be treated as independent repeats"
        )
    for column in CONSISTENT_COLUMNS:
        if frame[column].nunique() != 1:
            raise ValueError(
                f"Mixed {column} conditions; compare one consistent run at a time"
            )


def _summarize(frame):
    """모델·비율별 평균, 표본 SD, 실제 seed 수. seed 가 1개면 SD 는 빈 값(NaN)."""
    grouped = frame.groupby(["model", "ratio"])
    summary = grouped[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary["seed_count"] = grouped["seed"].nunique()
    return summary.reset_index()


def _plot(summary, metric, ylabel, title, path):
    """비율(%)에 따른 지표 변화를 모델별 선으로 그린다."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for model, rows in summary.groupby("model"):
        rows = rows.sort_values("ratio")
        # 단일 seed 의 SD 는 CSV 에서 빈 값으로 두고, 그래프에서만 0 으로 그린다.
        ax.errorbar(
            rows["ratio"] * 100,
            rows[metric + "_mean"],
            yerr=rows[metric + "_std"].fillna(0),
            marker="o",
            capsize=3,
            label=model,
        )
    ax.set_xlabel("Labeled fraction of training split (%)")
    ax.set_ylabel(ylabel)
    if metric in ["accuracy", "macro_f1"]:
        ax.set_ylim(0, 1)
    ax.set_title(title + "\nMean; sample SD shown only for multiple seeds")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare(csv_path):
    """summary.csv 와 *_comparison.png 를 results.csv 옆에 저장하고 요약표를 반환한다."""
    csv_path = Path(csv_path)
    frame = pd.read_csv(csv_path)
    _check_consistency(frame)

    summary = _summarize(frame)
    summary.to_csv(csv_path.parent / "summary.csv", index=False)

    title = (
        "SMOKE TEST — tiny CIFAR-10 subsets, 1 epoch"
        if bool(frame["smoke"].iloc[0])
        else "CIFAR-10 — fixed validation/test split"
    )
    for metric, ylabel in PLOTS:
        _plot(
            summary, metric, ylabel, title, csv_path.parent / f"{metric}_comparison.png"
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()
    compare(args.input)
