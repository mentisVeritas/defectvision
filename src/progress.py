"""tqdm progress bars for DefectVision training."""

from __future__ import annotations

import torch
import torch.nn as nn
from tqdm import tqdm


def run_train_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    desc: str = "Training",
    epoch: int | None = None,
    total_epochs: int | None = None,
    max_grad_norm: float | None = None,
) -> float:
    """Run one training epoch; returns mean loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    bar_desc = desc
    if epoch is not None and total_epochs is not None:
        bar_desc = f"{desc} [{epoch}/{total_epochs}]"

    loop = tqdm(dataloader, desc=bar_desc, leave=True, dynamic_ncols=True)
    for batch in loop:
        images = batch.to(device)
        optimizer.zero_grad()

        reconstructed = model(images)
        loss = criterion(reconstructed, images)
        loss.backward()
        if max_grad_norm is not None and max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1
        loop.set_postfix(loss=f"{total_loss / num_batches:.4f}")

    return total_loss / max(num_batches, 1)


def run_val_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    desc: str = "Validation",
    epoch: int | None = None,
    total_epochs: int | None = None,
    best_val_loss: float | None = None,
) -> float:
    """Run one validation epoch; returns mean MSE loss."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    bar_desc = desc
    if epoch is not None and total_epochs is not None:
        bar_desc = f"{desc} [{epoch}/{total_epochs}]"

    loop = tqdm(dataloader, desc=bar_desc, leave=True, dynamic_ncols=True)
    with torch.no_grad():
        for batch in loop:
            images = batch.to(device)
            reconstructed = model(images)
            loss = criterion(reconstructed, images)

            total_loss += loss.item()
            num_batches += 1
            avg_loss = total_loss / num_batches

            postfix: dict[str, str] = {"loss": f"{avg_loss:.4f}"}
            if best_val_loss is not None and best_val_loss < float("inf"):
                postfix["best"] = f"{best_val_loss:.4f}"
            loop.set_postfix(**postfix)

    return total_loss / max(num_batches, 1)
