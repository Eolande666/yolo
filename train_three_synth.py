import os
import shutil

import torch
from ultralytics import YOLO


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
PAPER_WEIGHTS_DIR = os.path.join(WORKSPACE_DIR, "paper_complex_background", "weights")

DATASETS = {
    "city": os.path.join(BASE_DIR, "datasets", "drone_synth_city", "data.yaml"),
    "mountain": os.path.join(BASE_DIR, "datasets", "drone_synth_mountain", "data.yaml"),
    "field": os.path.join(BASE_DIR, "datasets", "drone_synth_field", "data.yaml"),
}


def completed_epoch(run_name):
    results_csv = os.path.join(BASE_DIR, "runs", "detect", run_name, "results.csv")
    if not os.path.exists(results_csv):
        return -1

    last_epoch = -1
    with open(results_csv, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("epoch,") or not line.strip():
                continue
            first = line.split(",", 1)[0].strip()
            if first.isdigit():
                last_epoch = int(first)
    return last_epoch


def copy_best_weight(name, run_name):
    best_pt = os.path.join(BASE_DIR, "runs", "detect", run_name, "weights", "best.pt")
    if not os.path.exists(best_pt):
        raise FileNotFoundError(f"best.pt was not found for {name}: {best_pt}")

    os.makedirs(PAPER_WEIGHTS_DIR, exist_ok=True)
    dest = os.path.join(PAPER_WEIGHTS_DIR, f"yolov8n-UAV-{name}.pt")
    shutil.copy2(best_pt, dest)
    print(f"Copied best model to: {dest}")
    return dest


def train_one(name, data_yaml):
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"Missing dataset yaml for {name}: {data_yaml}")

    print("=" * 80)
    print(f"Training YOLOv8n for {name}")
    print(f"Data: {data_yaml}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print("=" * 80)

    model = YOLO(os.path.join(BASE_DIR, "yolov8n.pt"))
    run_name = f"drone_synth_{name}_yolov8n"
    weights_dir = os.path.join(BASE_DIR, "runs", "detect", run_name, "weights")
    existing_best = os.path.join(BASE_DIR, "runs", "detect", run_name, "weights", "best.pt")
    if os.path.exists(existing_best) and completed_epoch(run_name) >= 20:
        print(f"Found existing completed run for {name}; copying it and skipping retrain.")
        return copy_best_weight(name, run_name)

    existing_last = os.path.join(weights_dir, "last.pt")
    if os.path.exists(existing_last):
        print(f"Found partial run for {name}; resuming from {existing_last}.")
        YOLO(existing_last).train(resume=True)
        return copy_best_weight(name, run_name)

    model.train(
        data=data_yaml,
        epochs=20,
        imgsz=640,
        batch=8,
        workers=0,
        device="mps",
        project=os.path.join(BASE_DIR, "runs", "detect"),
        name=run_name,
        exist_ok=True,
        patience=20,
        single_cls=True,
        amp=False,
        cache=False,
        verbose=True,
        mosaic=0.1,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.2,
        fliplr=0.5,
        degrees=1.0,
        scale=0.1,
        translate=0.03,
        optimizer="AdamW",
        lr0=0.0003,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=5,
        save=True,
        save_period=5,
        val=True,
        plots=False,
    )

    return copy_best_weight(name, run_name)


def main():
    trained = []
    for name in ("city", "mountain", "field"):
        trained.append(train_one(name, DATASETS[name]))

    print("=" * 80)
    print("All models copied to paper_complex_background/weights:")
    for path in trained:
        print(path)


if __name__ == "__main__":
    main()
