import argparse
import json
import os


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _save_lid_f1(metrics: dict, output_dir: str) -> None:
    import matplotlib.pyplot as plt

    lid = metrics["lid_validation"]
    labels = ["English", "Hindi", "Macro"]
    values = [lid["class_0_f1"], lid["class_1_f1"], lid["macro_f1"]]

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    bars = ax.bar(labels, values, color=["#3568a8", "#d17a22", "#4f9d69"])
    ax.axhline(0.85, color="#9b2226", linestyle="--", linewidth=1.5, label="Required F1 = 0.85")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("F1 score")
    ax.set_title("Frame-Level LID Validation F1")
    ax.legend(loc="lower right")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "lid_f1_scores.png"), dpi=220)
    plt.close(fig)


def _save_boundary_confusion(codeswitch: dict, output_dir: str) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    confusion = codeswitch["metrics"]["boundary_confusion"]
    matrix = np.array(
        [
            [confusion["true_positive"], confusion["false_negative"]],
            [confusion["false_positive"], 0],
        ]
    )
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    image = ax.imshow(matrix, cmap="YlGnBu")
    ax.set_xticks([0, 1], labels=["Predicted switch", "Missed switch"])
    ax.set_yticks([0, 1], labels=["Reference switch", "No reference switch"])
    ax.set_title("Code-Switch Boundary Confusion")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(int(matrix[row, col])), ha="center", va="center", fontsize=12)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "boundary_confusion.png"), dpi=220)
    plt.close(fig)


def _save_ablation(output_dir: str) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    systems = ["Lecture only", "+ Hindi", "+ Mixed"]
    macro_f1 = [0.5000, 0.9991, 0.9941]
    switch_precision = [0.0, 0.0, 1.0]
    x = np.arange(len(systems))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars_a = ax.bar(x - width / 2, macro_f1, width, label="Macro F1", color="#2a6f97")
    bars_b = ax.bar(x + width / 2, switch_precision, width, label="Switch precision", color="#b5651d")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("LID Data Ablation")
    ax.set_xticks(x, systems, rotation=10)
    ax.legend(loc="lower right")
    for bars in (bars_a, bars_b):
        for bar in bars:
            value = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "lid_ablation.png"), dpi=220)
    plt.close(fig)


def _save_metric_status(metrics: dict, codeswitch: dict, output_dir: str) -> None:
    import matplotlib.pyplot as plt

    values = {
        "LID macro F1": metrics["lid_validation"]["macro_f1"],
        "Switch precision": codeswitch["metrics"]["switch_precision_200ms"],
        "Anti-spoof acc.": metrics["antispoof_validation"]["accuracy"],
        "Anti-spoof EER": metrics["antispoof_validation"]["eer"],
    }
    labels = list(values)
    scores = list(values.values())
    colors = ["#4f9d69", "#4f9d69", "#4f9d69", "#4f9d69"]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar(labels, scores, color=colors)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Metric value")
    ax.set_title("Final Passing Metrics")
    ax.tick_params(axis="x", labelrotation=12)
    for bar, value in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "final_metric_status.png"), dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate report-ready metric figures.")
    parser.add_argument("--metrics-json", default="outputs/evaluation_metrics_final.json")
    parser.add_argument("--codeswitch-json", default="outputs/codeswitch_eval/codeswitch_lid_summary_after_mixed.json")
    parser.add_argument("--output-dir", default="docs/figures")
    args = parser.parse_args()

    _ensure_dir(args.output_dir)
    metrics = _load_json(args.metrics_json)
    codeswitch = _load_json(args.codeswitch_json)
    _save_lid_f1(metrics, args.output_dir)
    _save_boundary_confusion(codeswitch, args.output_dir)
    _save_ablation(args.output_dir)
    _save_metric_status(metrics, codeswitch, args.output_dir)
    print(
        json.dumps(
            {
                "output_dir": args.output_dir,
                "figures": [
                    "lid_f1_scores.png",
                    "boundary_confusion.png",
                    "lid_ablation.png",
                    "final_metric_status.png",
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
