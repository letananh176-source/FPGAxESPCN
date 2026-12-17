"""Tạo VideoSR ×2 từ hai bản mã hoá riêng của cùng một video."""

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import tempfile

import av
import numpy as np
from PIL import Image


SUFFIXES = {".mp4", ".mkv", ".webm", ".mov"}
FIELDS = ("image_id", "video_id", "split", "lr_pts_s", "hr_pts_s", "mae", "interval_s",
          "lr_source", "hr_source")
SPLITS = ("train", "val", "test")


def source(folder, name):
    files = [p for p in folder.iterdir() if p.is_file() and p.stem.upper() == name
             and p.suffix.lower() in SUFFIXES]
    if len(files) != 1:
        raise ValueError(f"{folder}: cần đúng một video {name} (mp4, mkv, webm, mov).")
    return files[0]


def signature(path):
    info = path.stat()
    return f"{path.name}:{info.st_size}:{info.st_mtime_ns}"


def next_split(assignments):
    """Ba video đầu phủ ba tập. Sau đó bổ sung theo tỉ lệ 8:1:1."""
    counts = Counter(assignments.values())
    for split in SPLITS:
        if not counts[split]:
            return split
    weights = {"train": 8, "val": 1, "test": 1}
    return max(SPLITS, key=lambda s: (len(assignments) + 1) * weights[s] - counts[s] * 10)


def frames(container, stream):
    previous = None
    for frame in container.decode(stream):
        if frame.pts is None or frame.time_base is None:
            raise ValueError("Frame thiếu PTS hoặc time base.")
        timestamp = float(frame.pts * frame.time_base)
        if previous is not None and timestamp <= previous:
            raise ValueError("PTS không tăng dần.")
        previous = timestamp
        yield timestamp, frame
    if previous is None:
        raise ValueError("Không giải mã được frame nào.")


def synchronized(lr, hr, interval, tolerance):
    """Ghép theo PTS gốc, kể cả khi hai stream có FPS khác nhau."""
    left, right = next(lr), next(hr)
    target = None
    while left is not None and right is not None:
        delta = left[0] - right[0]
        if abs(delta) <= tolerance:
            if target is None:
                target = left[0]
            if left[0] + 1e-8 >= target:
                yield left, right
                # Bỏ qua các mốc mất frame thay vì lấy mẫu dồn sau khoảng trống.
                target += (1 + math.floor((left[0] + 1e-8 - target) / interval)) * interval
            left, right = next(lr, None), next(hr, None)
        elif delta < 0:
            left = next(lr, None)
        else:
            right = next(hr, None)


def thumbnail(image):
    # Chỉ thu nhỏ để kiểm tra nội dung. PNG luôn lấy từ frame giải mã gốc.
    return np.asarray(image.convert("L").resize((96, 54), Image.Resampling.BOX), dtype=np.int16)


def extract(sources, stage, video_id, split, interval):
    rows = []
    previous = None
    rejected = Counter()
    lr_path, hr_path = sources
    lr_sig, hr_sig = map(signature, sources)
    with av.open(str(lr_path)) as lr, av.open(str(hr_path)) as hr:
        if not lr.streams.video or not hr.streams.video:
            raise ValueError("File không có luồng video.")
        low, high = lr.streams.video[0], hr.streams.video[0]
        rates = [float(s.average_rate or 0) for s in (low, high)]
        if min(rates) <= 0:
            raise ValueError("Không xác định được FPS.")
        tolerance = min(0.010, 0.45 / max(rates))
        lo, hi = low.codec_context, high.codec_context
        if (hi.width, hi.height) != (2 * lo.width, 2 * lo.height):
            raise ValueError("Kích thước HR phải gấp đôi LR theo cả hai chiều.")
        durations = [float(s.duration * s.time_base) if s.duration is not None else
                     c.duration / av.time_base if c.duration is not None else None
                     for c, s in ((lr, low), (hr, high))]
        if None not in durations and abs(durations[0] - durations[1]) > max(0.1, 2 / min(rates)):
            raise ValueError(f"Thời lượng hai luồng lệch nhau: {durations} giây.")
        print(f"{video_id} → {split}: {lo.width}×{lo.height} @ {rates[0]:g} fps, "
              f"{hi.width}×{hi.height} @ {rates[1]:g} fps", flush=True)
        pairs = synchronized(frames(lr, low), frames(hr, high), interval, tolerance)
        for (lt, left), (ht, right) in pairs:
            if (right.width, right.height) != (2 * left.width, 2 * left.height):
                raise ValueError("Tỉ lệ frame thay đổi giữa video.")
            small, large = left.to_image(), right.to_image()
            preview = thumbnail(small)
            mae = float(np.abs(preview - thumbnail(large)).mean())
            if mae > 18:
                rejected["lệch"] += 1
                continue
            if previous is not None and np.abs(preview - previous).mean() < 1:
                rejected["trùng"] += 1
                continue
            previous = preview
            image_id = f"{video_id}_{len(rows) + 1:06d}"
            for side, image in (("LR", small), ("HR", large)):
                image.save(stage / side / f"{image_id}.png", compress_level=3)
            rows.append({
                "image_id": image_id, "video_id": video_id, "split": split,
                "lr_pts_s": f"{lt:.9f}", "hr_pts_s": f"{ht:.9f}", "mae": f"{mae:.3f}",
                "interval_s": str(interval), "lr_source": lr_sig, "hr_source": hr_sig,
            })
            if len(rows) % 100 == 0:
                print(f"  {video_id}: {len(rows)} cặp", flush=True)
    if not rows:
        raise ValueError("Không có cặp hợp lệ. Kiểm tra PTS và nội dung hai video.")
    print(f"  Giữ {len(rows)} cặp, bỏ {rejected['trùng']} gần trùng, {rejected['lệch']} nghi lệch.")
    return rows


def paths(root, row):
    return [root / row["split"] / side / (row["image_id"] + ".png") for side in ("LR", "HR")]


def publish(root, stage, existing, rows):
    """Chỉ cập nhật CSV sau khi ghi thành công cả hai ảnh của mọi cặp."""
    manifest = stage / "metadata.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(existing)
        writer.writerows(rows)
    created = []
    try:
        for row in rows:
            for target in paths(root, row):
                target.hardlink_to(stage / target.parent.name / target.name)
                created.append(target)
        manifest.replace(root / manifest.name)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def build(root, interval):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = root / "metadata.csv"
    existing = []
    if manifest.exists():
        with manifest.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(FIELDS):
                raise ValueError(f"Sai định dạng {manifest}.")
            existing = list(reader)
    assignments = {}
    fingerprints = {}
    for row in existing:
        video_id = row["video_id"]
        if float(row["interval_s"]) != interval:
            print(f"Khoảng lấy mẫu cũ là {row['interval_s']} giây. Dùng VIDEO_ROOT khác để đổi INTERVAL.")
            return 1
        fingerprints[video_id] = (row["lr_source"], row["hr_source"])
        if row["split"] not in SPLITS or assignments.setdefault(video_id, row["split"]) != row["split"]:
            raise ValueError(f"{video_id}: split không nhất quán.")
        if not all(path.is_file() for path in paths(root, row)):
            raise ValueError(f"Thiếu ảnh của {row['image_id']}. Kiểm tra {manifest}.")
    folders = sorted(p for p in raw.iterdir() if p.is_dir() and not p.name.startswith(".")
                     and any(f.suffix.lower() in SUFFIXES for f in p.iterdir()))
    if not folders:
        raise ValueError(f"Đặt LR.mp4 và HR.mp4 vào {raw}/001/ rồi chạy lại.")
    for split in SPLITS:
        for side in ("LR", "HR"):
            (root / split / side).mkdir(parents=True, exist_ok=True)
    failures = 0
    for folder in folders:
        video_id = folder.name
        try:
            sources = source(folder, "LR"), source(folder, "HR")
            if video_id in assignments:
                if fingerprints[video_id] != tuple(map(signature, sources)):
                    raise ValueError("Video đã đổi. Dùng VIDEO_ROOT khác để tạo bộ mới.")
                print(f"{video_id}: đã xử lý, bỏ qua.")
                continue
            split = next_split(assignments)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp)
                for side in ("LR", "HR"):
                    (stage / side).mkdir()
                rows = extract(sources, stage, video_id, split, interval)
                publish(root, stage, existing, rows)
            existing.extend(rows)
            assignments[video_id] = split
        except (ValueError, OSError, av.error.FFmpegError) as exc:
            print(f"Lỗi {video_id}: {exc}")
            failures += 1
    print(f"Tổng {len(existing)} cặp từ {len(assignments)} video, {failures} lỗi.")
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dataset/VideoSR"))
    parser.add_argument("--interval", type=float, default=3.0, help="Khoảng lấy mẫu (giây).")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval phải là số dương hữu hạn.")
    try:
        return build(args.root, args.interval)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
