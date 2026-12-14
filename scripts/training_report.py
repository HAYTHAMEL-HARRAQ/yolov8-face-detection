"""Pull the training log out of the checkpoint: curves + final validation metrics.

The checkpoint saved by Ultralytics keeps the per-epoch results of the run,
so this needs no access to the original Kaggle notebook.
Needs torch + ultralytics (requirements-torch.txt) and matplotlib.

    python scripts/training_report.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from _common import ROOT, save_json  # noqa: E402

CKPT = ROOT / "models" / "face_yolov8n.pt"


def main() -> None:
    # The file is a full pickle written by Ultralytics; only load checkpoints you trust.
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    args, log, best = ckpt["train_args"], ckpt["train_results"], ckpt["train_metrics"]
    epochs = log["epoch"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), dpi=130)
    for key, label in [("train/box_loss", "train box"), ("val/box_loss", "val box"),
                       ("train/cls_loss", "train cls"), ("val/cls_loss", "val cls")]:
        axes[0].plot(epochs, log[key], label=label)
    axes[0].set_title("Losses")
    for key, label in [("metrics/precision(B)", "precision"), ("metrics/recall(B)", "recall")]:
        axes[1].plot(epochs, log[key], label=label)
    axes[1].set_title("Precision / recall (val)")
    for key, label in [("metrics/mAP50(B)", "mAP@0.5"), ("metrics/mAP50-95(B)", "mAP@0.5:0.95")]:
        axes[2].plot(epochs, log[key], label=label)
    axes[2].set_title("mAP (val)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = ROOT / "docs" / "training_curves.png"
    fig.savefig(out)
    print(f"saved {out.relative_to(ROOT)}")

    save_json("training.json", {
        "source": "metrics logged by Ultralytics during training and stored in the checkpoint; best_epoch_val is the checkpoint the weights come from, scored on the dataset's own validation split",
        "base_model": args["model"],
        "dataset": "Roboflow 'Face-Detection' v7 (as named in the training config)",
        "epochs": int(epochs[-1]),
        "imgsz": args["imgsz"],
        "batch": args["batch"],
        "ultralytics_version": ckpt.get("version"),
        "trained_on": ckpt.get("date", "")[:10],
        "best_epoch_val": {
            "precision": round(best["metrics/precision(B)"], 3),
            "recall": round(best["metrics/recall(B)"], 3),
            "mAP50": round(best["metrics/mAP50(B)"], 3),
            "mAP50_95": round(best["metrics/mAP50-95(B)"], 3),
        },
    })


if __name__ == "__main__":
    main()
