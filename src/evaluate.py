"""독립 test 데이터 평가와 confusion matrix / 클래스별 지표 저장."""

import matplotlib

matplotlib.use("Agg")  # 화면 없이 파일로만 그림 저장
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.dataset import CLASSES  # noqa: E402
from src.utils import save_json  # noqa: E402

LABELS = list(range(len(CLASSES)))


def _predict(model, loader, device):
    """(정답 라벨 목록, 예측 라벨 목록)."""
    model.eval()
    actual, predicted = [], []
    with torch.inference_mode():
        for inputs, targets in loader:
            predicted.extend(model(inputs.to(device)).argmax(1).cpu().tolist())
            actual.extend(targets.tolist())
    return actual, predicted


def _save_confusion_matrix(matrix, output_dir):
    """confusion matrix 를 PNG 와 JSON 으로 저장한다."""
    fig, ax = plt.subplots(figsize=(9, 9))
    ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(
        ax=ax, xticks_rotation=45, colorbar=False
    )
    ax.set_title("Held-out test confusion matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png")
    plt.close(fig)
    save_json(output_dir / "confusion_matrix.json", matrix.tolist())


def evaluate(model, loader, device, output_dir):
    """test 데이터로 한 번 평가하고 결과 파일을 저장한 뒤 Accuracy / Macro F1 을 반환한다."""
    actual, predicted = _predict(model, loader, device)
    _save_confusion_matrix(
        confusion_matrix(actual, predicted, labels=LABELS), output_dir
    )
    save_json(
        output_dir / "classification_report.json",
        classification_report(
            actual,
            predicted,
            labels=LABELS,
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        ),
    )
    return dict(
        accuracy=accuracy_score(actual, predicted),
        macro_f1=f1_score(
            actual, predicted, labels=LABELS, average="macro", zero_division=0
        ),
    )
