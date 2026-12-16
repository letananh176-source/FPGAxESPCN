"""Huấn luyện ESPCN ×2 từ cấu hình [train] và [validation]."""

import csv
import math
import random
from pathlib import Path
import sys
from pickle import UnpicklingError
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai.src.datasets.div2k import DIV2KTrainDataset
from ai.src.evaluation import score_model, validation_paths
from ai.src.models.espcn import ESPCN
from ai.src.utils.metrics import LPIPSMetric
from ai.src.utils.runtime import choose_device, load_weights


METRICS_FIELDS = ("epoch", "train_mse", "val_psnr", "learning_rate", "val_lpips")


def save_checkpoint(data, path):
    """Ghi xong file tạm trước khi thay checkpoint cũ, kể cả khi ngắt giữa chừng."""
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(data, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_metrics(history, path):
    file = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                              prefix=path.name + ".", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            fields = METRICS_FIELDS
            if any("train_l1" in row for row in history):
                fields += ("train_l1",)
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(history)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def copy_weights(model):
    # clone giữ nguyên phiên bản tốt nhất trong khi Adam tiếp tục cập nhật mô hình.
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def train_epoch(model, loader, optimizer, device, loss_name="mse"):
    model.train()
    loss_fn = nn.L1Loss() if loss_name == "l1" else nn.MSELoss()
    total_loss = 0.0
    for lr, hr in loader:
        lr, hr = lr.to(device), hr.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(lr), hr)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * lr.size(0)
    mean_loss = total_loss / len(loader.dataset)
    if not math.isfinite(mean_loss):
        raise ValueError(f"{loss_name.upper()} không hữu hạn. Kiểm tra checkpoint và learning_rate.")
    return mean_loss


def run(config):
    options = config["train"]
    epochs = options["epochs"]
    batch_size = options["batch_size"]
    learning_rate = options["learning_rate"]
    seed = options["seed"]
    milestones = options.get("scheduler_milestones", [])
    gamma = options.get("scheduler_gamma", 0.1)
    lr_degradation = options.get("lr_degradation", "bicubic")
    loss_name = options.get("loss", "mse")
    if loss_name not in ("mse", "l1"):
        raise ValueError('train.loss phải là "mse" hoặc "l1".')
    if type(epochs) is not int or epochs < 1:
        raise ValueError("train.epochs phải là tổng số epoch nguyên dương.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("train.batch_size phải là số nguyên dương.")
    if type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("train.learning_rate phải là số dương hữu hạn.")
    if any(type(epoch) is not int or epoch < 1 for epoch in milestones) or milestones != sorted(set(milestones)):
        raise ValueError("train.scheduler_milestones phải là các epoch nguyên dương theo thứ tự tăng dần.")
    if type(gamma) not in (int, float) or not 0 < gamma < 1:
        raise ValueError("train.scheduler_gamma phải lớn hơn 0 và nhỏ hơn 1.")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("train.seed phải là số nguyên trong khoảng 0 đến 2^63 − 1.")
    if options["init_weights"] and options["resume_from"]:
        raise ValueError("Chỉ chọn một trong hai: train.init_weights hoặc train.resume_from.")

    device = choose_device(options["device"])
    dataset = DIV2KTrainDataset(
        options["images_dir"], options["image_pattern"], options["max_images"],
        options["patches_per_image"], options["patch_size"],
        lr_degradation=lr_degradation,
        bsrgan_probability=options.get("bsrgan_probability", 0.3),
    )
    generator = torch.Generator()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
    validation = config["validation"]
    paths = validation_paths(validation)
    lpips_metric = LPIPSMetric(device)

    torch.manual_seed(seed)
    model = ESPCN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = None
    history = []
    completed = best_epoch = 0
    best_psnr = -math.inf
    best_weights = None
    if options["resume_from"]:
        try:
            checkpoint = torch.load(options["resume_from"], map_location="cpu", weights_only=True)
        except (EOFError, RuntimeError, UnpicklingError) as exc:
            raise ValueError(f"Không đọc được checkpoint để train tiếp: {options['resume_from']}") from exc
        required = {"model_state_dict", "optimizer_state_dict", "epoch", "best_epoch",
                    "best_model_state_dict", "seed"}
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            raise ValueError("resume_from cần last.pth của lượt train. Dùng init_weights cho file chỉ chứa trọng số.")
        completed = checkpoint["epoch"]
        if epochs < completed:
            raise ValueError(f"Checkpoint đã xong epoch {completed}. Hãy đặt epochs ≥ {completed}.")
        seed = checkpoint["seed"]
        best_epoch = checkpoint["best_epoch"]
        best_weights = checkpoint["best_model_state_dict"]
        # Chấm lại các bộ trọng số đang có theo tập validation người dùng chọn.
        model.load_state_dict(best_weights)
        best_psnr = score_model(model, paths, device, validation, lpips_metric=lpips_metric).psnr
        model.load_state_dict(checkpoint["model_state_dict"])
        scheduler_state = checkpoint.get("scheduler_state_dict")
        if scheduler_state is not None:
            scheduler = MultiStepLR(optimizer, milestones=[])
            scheduler.load_state_dict(scheduler_state)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = checkpoint.get("metrics_history", [])
        if best_epoch != completed:
            current_psnr = score_model(model, paths, device, validation, lpips_metric=lpips_metric).psnr
            if current_psnr > best_psnr:
                best_epoch, best_psnr, best_weights = completed, current_psnr, copy_weights(model)
        print(f"Đã nạp epoch {completed}, trạng thái Adam và seed từ {options['resume_from']}.")
        previous_degradation = checkpoint.get("lr_degradation", "bicubic")
        if epochs > completed and lr_degradation != previous_degradation:
            print(f"Tạo LR từ epoch {completed + 1}: {previous_degradation} → {lr_degradation}.")
    else:
        if milestones:
            scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=gamma)
        if options["init_weights"]:
            load_weights(model, options["init_weights"])
            best_weights = copy_weights(model)
            initial_scores = score_model(model, paths, device, validation, lpips_metric=lpips_metric)
            best_psnr = initial_scores.psnr
            print(f"Khởi tạo từ {options['init_weights']} | PSNR trước khi train: {best_psnr:.2f} dB | "
                  f"LPIPS {initial_scores.lpips:.4f}")

    output = Path(options["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    last_path, best_path = output / "last.pth", output / "best.pth"
    metrics_path = output / "metrics.csv"
    print(f"Thiết bị {device} | {len(dataset.image_paths)} ảnh train | {len(dataset)} patch/epoch | "
          f"{len(loader)} batch/epoch | {len(paths)} ảnh validation | "
          f"learning_rate={optimizer.param_groups[0]['lr']} | seed={seed} | "
          f"LR train={lr_degradation} | loss={loss_name}", flush=True)
    if completed == epochs:
        # Hỗ trợ sao chép lượt train đã hoàn tất sang output_dir mới.
        checkpoint.update(best_epoch=best_epoch, best_psnr=best_psnr, best_model_state_dict=best_weights)
        save_checkpoint(best_weights, best_path)
        save_checkpoint(checkpoint, last_path)
        save_metrics(history, metrics_path)
        print(f"Đã đạt {epochs} epoch. Checkpoint tại {output}")
        return

    for epoch in range(completed + 1, epochs + 1):
        # Seed theo epoch tái lập thứ tự ảnh, crop và suy giảm LR sau khi resume.
        random.seed(seed + epoch)
        generator.manual_seed((seed + epoch) % 2**63)
        epoch_lr = optimizer.param_groups[0]["lr"]
        # Pillow RGB dùng 4 byte/pixel. Với tập lớn, đọc theo patch để giới hạn RAM.
        cache_bytes = len(dataset) * dataset.patch_size**2 * 4
        if lr_degradation == "mixed" and dataset.patches_per_image > 1 and cache_bytes <= 512 * 1024**2:
            dataset.prepare_epoch(seed + epoch, min(4, torch.get_num_threads()))
        mean_loss = train_epoch(model, loader, optimizer, device, loss_name)
        scores = score_model(model, paths, device, validation, lpips_metric=lpips_metric)
        psnr = scores.psnr
        if math.isnan(psnr):
            raise ValueError("PSNR validation là NaN. Kiểm tra ảnh hoặc tham số huấn luyện.")
        weights = copy_weights(model)
        improved = psnr > best_psnr
        if improved:
            best_epoch, best_psnr, best_weights = epoch, psnr, weights
        if improved or epoch == completed + 1:
            save_checkpoint(best_weights, best_path)
        history.append({
            "epoch": epoch, f"train_{loss_name}": mean_loss, "val_psnr": psnr,
            "learning_rate": epoch_lr, "val_lpips": scores.lpips,
        })
        if scheduler is not None:
            scheduler.step()
        save_checkpoint({
            "epoch": epoch,
            "model_state_dict": weights,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "metrics_history": history,
            "seed": seed,
            "lr_degradation": lr_degradation,
            "bsrgan_probability": dataset.bsrgan_probability,
            "loss": loss_name,
            "best_epoch": best_epoch,
            "best_psnr": best_psnr,
            "best_model_state_dict": best_weights,
        }, last_path)
        save_metrics(history, metrics_path)
        print(f"Epoch {epoch}/{epochs} | {loss_name.upper()} train {mean_loss:.6f} | "
              f"PSNR validation {psnr:.2f} dB | LPIPS validation {scores.lpips:.4f} | "
              f"LR {epoch_lr:.6g} | tốt nhất {best_psnr:.2f} dB (epoch {best_epoch})",
              flush=True)

    print(f"Trọng số tốt nhất: {best_path}\nCheckpoint để train tiếp: {last_path}\nLịch sử train: {metrics_path}")


if __name__ == "__main__":
    from ai.run import main
    main(default_mode="train")
