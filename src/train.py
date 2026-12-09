"""선형 head 학습과 CNN fine-tuning 에 공통으로 쓰는 지도학습 루프."""

import copy
import time

import torch

from src.models import training_mode
from src.utils import synchronize


def _validation_loss(model, loader, criterion, device):
    """validation 전체의 샘플 평균 loss."""
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for inputs, targets in loader:
            loss = criterion(model(inputs.to(device)), targets.to(device))
            total += loss.item() * len(targets)
    return total / len(loader.dataset)


def fit(
    model, train_loader, validation_loader, device, epochs, lr, weight_decay, patience
):
    """train 데이터로 학습하고 validation loss 가 가장 낮았던 가중치로 복원한다.

    patience 가 0 이면 early stopping 을 쓰지 않는다.
    반환값: (학습 시간[초], epoch별 loss 기록)
    """
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    criterion = torch.nn.CrossEntropyLoss()
    best_loss, bad_epochs = float("inf"), 0
    best_state, history = None, []

    synchronize(device)
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        training_mode(model)
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(targets)

        val_loss = _validation_loss(model, validation_loader, criterion, device)
        history.append(
            dict(
                epoch=epoch,
                train_loss=train_loss / len(train_loader.dataset),
                val_loss=val_loss,
            )
        )
        print(f"Epoch {epoch}/{epochs}: validation loss={val_loss:.4f}", flush=True)

        # 최저 validation loss 갱신 시 가중치 보관, 아니면 patience 카운트
        if val_loss < best_loss:
            best_loss, bad_epochs = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if patience and bad_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError(
            "No valid training epoch; check epochs and non-finite losses"
        )
    model.load_state_dict(best_state)
    synchronize(device)
    return time.perf_counter() - started, history
