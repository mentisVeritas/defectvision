"""Training loop for DefectVision convolutional autoencoder (good images only)."""

from __future__ import annotations

import logging
from typing import Any

import torch.nn as nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.dataset import create_train_dataloader, create_val_dataloader
from src.losses import build_loss
from src.model import build_model, get_model_architecture, get_model_checkpoint_path
from src.progress import run_train_epoch, run_val_epoch
from src.utils import (
    get_device,
    load_best_val_loss,
    load_checkpoint,
    plot_training_curves,
    resolve_path,
    save_checkpoint,
)

logger = logging.getLogger(__name__)


def _get_optimizer(config: dict[str, Any], model: nn.Module) -> torch.optim.Optimizer:
    """Build optimizer from config."""
    lr = config["training"]["learning_rate"]
    name = config["training"]["optimizer"].lower()
    if name == "adam":
        return Adam(model.parameters(), lr=lr)
    if name == "sgd":
        return SGD(model.parameters(), lr=lr, momentum=0.9)
    raise ValueError(f"Unsupported optimizer: {name}")


def _get_scheduler(config: dict[str, Any], optimizer) -> ReduceLROnPlateau | None:
    """Optional ReduceLROnPlateau on validation loss."""
    sched_cfg = config.get("training", {}).get("lr_scheduler", {})
    if not sched_cfg.get("enabled", False):
        return None
    return ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(sched_cfg.get("factor", 0.5)),
        patience=int(sched_cfg.get("patience", 5)),
        min_lr=float(sched_cfg.get("min_lr", 1e-5)),
    )


def train_model(
    config: dict[str, Any],
    resume: bool = False,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """
    Full training pipeline on normal (good) images only.

    Progress display:
      Epoch N/M
      Training [N/M]:   ... loss=0.089
      Validation [N/M]: ... loss=0.083 best=0.082
      train_loss=0.0897 val_loss=0.0828
    """
    train_cfg = config["training"]
    device = get_device(train_cfg.get("device", "auto"))

    train_loader = create_train_dataloader(config)
    val_loader = create_val_dataloader(config)

    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    logger.info(
        "Dataset: %d train + %d val good images "
        "(%d + %d batches, batch_size=%d, lr=%g)",
        n_train,
        n_val,
        len(train_loader),
        len(val_loader),
        train_cfg["batch_size"],
        train_cfg["learning_rate"],
    )

    architecture = get_model_architecture(config)
    model = build_model(config).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Architecture: %s (%d trainable parameters)", architecture, n_params)
    print(f"Architecture: {architecture}  params={n_params:,}")

    optimizer = _get_optimizer(config, model)
    criterion = build_loss(config)
    scheduler = _get_scheduler(config, optimizer)
    grad_clip = train_cfg.get("grad_clip_norm")

    checkpoint_dir = resolve_path(train_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    last_path = checkpoint_dir / "last.pth"
    best_path = resolve_path(get_model_checkpoint_path(config, for_training_best=True))

    start_epoch = 1
    best_val_loss = float("inf")
    patience_counter = 0
    patience = train_cfg["early_stopping_patience"]
    epochs = epochs_override or train_cfg["epochs"]

    ckpt_arch_for_best: str | None = None
    if best_path.exists():
        try:
            import torch

            best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
            ckpt_arch_for_best = str(best_ckpt.get("architecture", "conv_ae")).lower()
            if ckpt_arch_for_best == architecture:
                best_val_loss = load_best_val_loss(best_path)
            else:
                logger.info(
                    "Ignoring previous best checkpoint (%s != %s).",
                    ckpt_arch_for_best,
                    architecture,
                )
        except (FileNotFoundError, RuntimeError, Exception):
            pass

    if resume or train_cfg.get("resume", False):
        if last_path.exists():
            try:
                import torch

                ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
                ckpt_arch = str(ckpt.get("architecture", "conv_ae")).lower()
                if ckpt_arch != architecture:
                    logger.warning(
                        "Checkpoint architecture %r != config %r; starting fresh.",
                        ckpt_arch,
                        architecture,
                    )
                    print(
                        f"Checkpoint is {ckpt_arch!r}, config wants {architecture!r} "
                        "— training from scratch."
                    )
                else:
                    start_epoch, _ = load_checkpoint(last_path, model, optimizer)
                    start_epoch += 1
                    logger.info(
                        "Resumed from epoch %d, next epoch: %d (best_val_loss=%.6f)",
                        start_epoch - 1,
                        start_epoch,
                        best_val_loss,
                    )
            except Exception as exc:
                logger.warning("Could not resume from %s: %s", last_path, exc)
                print(f"Resume failed ({exc}); starting fresh.")
        else:
            logger.info("Resume requested but no checkpoint found; starting fresh.")

    train_losses: list[float] = []
    val_losses: list[float] = []

    loss_cfg = train_cfg.get("loss", {})
    print(
        f"lr={train_cfg['learning_rate']}, "
        f"loss=mse×{loss_cfg.get('mse_weight', 1.0)} + ssim×{loss_cfg.get('ssim_weight', 0.5)}"
    )

    for epoch in range(start_epoch, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")

        train_loss = run_train_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            desc="Training",
            epoch=epoch,
            total_epochs=epochs,
            max_grad_norm=grad_clip,
        )
        val_loss = run_val_epoch(
            model,
            val_loader,
            criterion,
            device,
            desc="Validation",
            epoch=epoch,
            total_epochs=epochs,
            best_val_loss=best_val_loss,
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if scheduler is not None:
            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]["lr"]
            msg = f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} lr={current_lr:.2e}"
        else:
            msg = f"train_loss={train_loss:.4f} val_loss={val_loss:.4f}"
        print(msg)
        logger.info("Epoch %d/%d %s", epoch, epochs, msg)

        ckpt_extra = {"architecture": architecture}
        save_checkpoint(model, optimizer, epoch, val_loss, last_path, extra=ckpt_extra)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(model, optimizer, epoch, val_loss, best_path, extra=ckpt_extra)
            logger.info("New best model saved (val_loss=%.6f)", val_loss)
        else:
            patience_counter += 1

        if train_cfg.get("save_every", 0) > 0 and epoch % train_cfg["save_every"] == 0:
            periodic_path = checkpoint_dir / f"epoch_{epoch:03d}.pth"
            save_checkpoint(
                model, optimizer, epoch, val_loss, periodic_path, extra=ckpt_extra
            )

        if patience_counter >= patience:
            print(f"Early stopping (patience={patience})")
            logger.info("Early stopping after %d epochs without improvement.", patience)
            break

    results_dir = resolve_path("assets/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_training_curves(
        train_losses,
        val_losses,
        results_dir / "training_curves.png",
    )

    print(f"\nDone. Best model: {best_path} (val_loss={best_val_loss:.6f})")
    print("Run: python scripts/evaluate.py  (Accuracy/F1/AUC on test set)")

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val_loss,
        "epochs_run": len(train_losses),
    }
