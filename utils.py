from __future__ import annotations

import json
import os
import random
import tempfile
import time
from numbers import Number
from typing import Any, Dict, List, Optional, Sequence

os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tempfile.gettempdir(), "xdg-cache"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))
os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

__all__ = [
    "set_seed",
    "get_device",
    "save_results",
    "load_results",
    "Timer",
    "plot_bar",
    "plot_curves",
    "plot_heatmap",
    "plot_scatter",
    "aggregate_seeds",
    "setup_experiment",
    "format_table",
    "fmt_mean_std",
]

_DEVICE_CACHE: Optional[torch.device] = None
_DEVICE_PRINTED = False


def _ensure_parent_dir(path: str) -> None:
    directory = os.path.dirname(os.path.abspath(os.fspath(path)))
    if directory:
        os.makedirs(directory, exist_ok=True)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _to_numeric_scalar(value: Any) -> Optional[float]:
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        return float(value.detach().cpu().item())
    if isinstance(value, np.generic):
        if isinstance(value, np.bool_):
            return None
        return float(value.item())
    if isinstance(value, Number):
        return float(value)
    return None


def _finalize_figure(fig: plt.Figure, save_path: str) -> str:
    _ensure_parent_dir(save_path)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    global _DEVICE_CACHE, _DEVICE_PRINTED

    if _DEVICE_CACHE is None:
        _DEVICE_CACHE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not _DEVICE_PRINTED:
        print(f"Using device: {_DEVICE_CACHE}")
        _DEVICE_PRINTED = True

    return _DEVICE_CACHE


def save_results(data: Dict[str, Any], path: str) -> None:
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, default=_json_default)


def load_results(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


class Timer:
    def __init__(self, name: str):
        self.name = name
        self.elapsed: Optional[float] = None
        self._start: Optional[float] = None

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._start is None:
            self.elapsed = 0.0
        else:
            self.elapsed = time.perf_counter() - self._start
        print(f"{self.name}: {self.elapsed:.1f}s")
        return False


def plot_bar(
    data: Dict[str, Dict[str, float]],
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: str,
) -> str:
    labels = list(data.keys())
    means = [float(data[label]["mean"]) for label in labels]
    stds = [float(data[label]["std"]) for label in labels]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        labels,
        means,
        yerr=stds,
        color="steelblue",
        edgecolor="black",
        capsize=5,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return _finalize_figure(fig, save_path)


def plot_curves(
    curves: Dict[str, Dict[str, Sequence[float]]],
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: str,
) -> str:
    fig, ax = plt.subplots(figsize=(8, 5))

    for label, stats in curves.items():
        mean = np.asarray(stats["mean"], dtype=float)
        std = np.asarray(stats["std"], dtype=float)
        x = np.arange(len(mean))
        line, = ax.plot(x, mean, label=label)
        ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=line.get_color())

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _finalize_figure(fig, save_path)


def plot_heatmap(
    matrix: Sequence[Sequence[float]],
    xlabels: Sequence[str],
    ylabels: Sequence[str],
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: str,
    fmt: str = ".2f",
) -> str:
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2:
        raise ValueError("matrix must be 2D")

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(array, cmap="Blues", aspect="auto")
    fig.colorbar(image, ax=ax)

    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_xticklabels(list(xlabels), rotation=45, ha="right")
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_yticklabels(list(ylabels))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    threshold = (float(np.max(array)) + float(np.min(array))) / 2.0 if array.size else 0.0
    for row_idx in range(array.shape[0]):
        for col_idx in range(array.shape[1]):
            value = array[row_idx, col_idx]
            color = "white" if value > threshold else "black"
            ax.text(
                col_idx,
                row_idx,
                format(value, fmt),
                ha="center",
                va="center",
                color=color,
            )

    fig.tight_layout()
    return _finalize_figure(fig, save_path)


def plot_scatter(
    x: Sequence[float],
    y: Sequence[float],
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: str,
    labels: Optional[Sequence[str]] = None,
) -> str:
    x_vals = np.asarray(x, dtype=float)
    y_vals = np.asarray(y, dtype=float)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x_vals, y_vals)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)

    if labels is not None:
        for x_val, y_val, label in zip(x_vals, y_vals, labels):
            ax.annotate(str(label), (x_val, y_val), textcoords="offset points", xytext=(4, 4), fontsize=8)

    fig.tight_layout()
    return _finalize_figure(fig, save_path)


def aggregate_seeds(all_metrics: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    aggregated: Dict[str, Dict[str, Any]] = {}
    values_by_key: Dict[str, List[float]] = {}

    for metrics in all_metrics:
        for key, value in metrics.items():
            if key.lower() == "seed":
                continue
            numeric_value = _to_numeric_scalar(value)
            if numeric_value is None:
                continue
            values_by_key.setdefault(key, []).append(numeric_value)

    for key, values in values_by_key.items():
        array = np.asarray(values, dtype=float)
        aggregated[key] = {
            "mean": float(np.mean(array)),
            "std": float(np.std(array)),
            "min": float(np.min(array)),
            "max": float(np.max(array)),
            "values": [float(v) for v in array.tolist()],
        }

    return aggregated


def setup_experiment(exp_id: str, base_dir: str = "experiments") -> str:
    exp_dir = os.path.join(base_dir, exp_id)
    figures_dir = os.path.join(exp_dir, "figures")

    if os.path.isdir(exp_dir):
        print(f"Warning: experiment directory already exists: {exp_dir}")
    else:
        os.makedirs(exp_dir, exist_ok=False)

    os.makedirs(figures_dir, exist_ok=True)
    return exp_dir


def format_table(headers: List[str], rows: List[List[Any]]) -> str:
    if not headers:
        raise ValueError("headers must not be empty")

    normalized_rows = [[str(cell) for cell in row] for row in rows]
    expected_columns = len(headers)
    for row in normalized_rows:
        if len(row) != expected_columns:
            raise ValueError("each row must match the number of headers")

    string_headers = [str(header) for header in headers]
    widths = [len(header) for header in string_headers]
    for row in normalized_rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def make_row(cells: Sequence[str]) -> str:
        return "| " + " | ".join(cell.ljust(widths[index]) for index, cell in enumerate(cells)) + " |"

    divider = "|" + "|".join("-" * (width + 2) for width in widths) + "|"
    lines = [make_row(string_headers), divider]
    lines.extend(make_row(row) for row in normalized_rows)
    return "\n".join(lines)


def fmt_mean_std(mean: float, std: Optional[float], decimals: int = 4) -> str:
    mean_str = f"{float(mean):.{decimals}f}"
    if std is None or float(std) == 0.0:
        return mean_str
    return f"{mean_str} ± {float(std):.{decimals}f}"


if __name__ == "__main__":
    print("Running utils.py self-test...")
    set_seed(123)

    rand_sample = random.random()
    np_sample = np.random.rand(3)
    torch_sample = torch.rand(3)
    print(f"Random sample: {rand_sample:.6f}")
    print(f"NumPy sample: {np_sample}")
    print(f"Torch sample: {torch_sample}")
    print(f"Device resolved to: {get_device()}")

    with tempfile.TemporaryDirectory() as tmpdir:
        experiment_dir = setup_experiment("demo_experiment", base_dir=tmpdir)
        figures_dir = os.path.join(experiment_dir, "figures")
        results_path = os.path.join(experiment_dir, "results.json")

        timer = Timer("sleep_test")
        with timer:
            time.sleep(0.05)
        print(f"Recorded elapsed time: {timer.elapsed:.4f}s")

        metrics = [
            {"seed": 1, "test_acc": 0.91, "loss": np.float32(0.23), "note": "baseline"},
            {"seed": 2, "test_acc": 0.93, "loss": np.float64(0.21), "note": "baseline"},
            {"seed": 3, "test_acc": 0.92, "loss": torch.tensor(0.22), "note": "baseline"},
        ]
        aggregated = aggregate_seeds(metrics)
        print("Aggregated metrics:", aggregated)

        save_results(
            {
                "seed": np.int64(123),
                "flag": np.bool_(True),
                "vector": np.array([1.0, 2.0, 3.0]),
                "tensor": torch.tensor([[1, 2], [3, 4]]),
                "aggregated": aggregated,
            },
            results_path,
        )
        loaded_results = load_results(results_path)
        print("Loaded results keys:", sorted(loaded_results.keys()))

        bar_path = plot_bar(
            {
                "baseline": {"mean": 0.91, "std": 0.01},
                "variant": {"mean": 0.93, "std": 0.02},
            },
            xlabel="Condition",
            ylabel="Accuracy",
            title="Bar Plot",
            save_path=os.path.join(figures_dir, "bar.png"),
        )
        curve_path = plot_curves(
            {
                "train": {"mean": [1.0, 0.8, 0.6], "std": [0.05, 0.04, 0.03]},
                "val": {"mean": [1.1, 0.9, 0.7], "std": [0.06, 0.05, 0.04]},
            },
            xlabel="Epoch",
            ylabel="Loss",
            title="Learning Curves",
            save_path=os.path.join(figures_dir, "curves.png"),
        )
        heatmap_path = plot_heatmap(
            matrix=np.array([[0.9, 0.1], [0.2, 0.8]]),
            xlabels=["Pred 0", "Pred 1"],
            ylabels=["True 0", "True 1"],
            xlabel="Predicted",
            ylabel="Actual",
            title="Heatmap",
            save_path=os.path.join(figures_dir, "heatmap.png"),
        )
        scatter_path = plot_scatter(
            x=[1, 2, 3],
            y=[0.91, 0.93, 0.92],
            xlabel="Seed",
            ylabel="Accuracy",
            title="Scatter",
            save_path=os.path.join(figures_dir, "scatter.png"),
            labels=["s1", "s2", "s3"],
        )

        print("Generated figures:")
        for figure_path in [bar_path, curve_path, heatmap_path, scatter_path]:
            print(f" - {figure_path}: {os.path.exists(figure_path)}")

        table = format_table(
            ["Condition", "Accuracy", "Loss"],
            [
                ["Baseline", fmt_mean_std(0.9782, 0.0012), fmt_mean_std(0.071, 0.003, decimals=3)],
                ["Distilled T=3", fmt_mean_std(0.9821, 0.0021), fmt_mean_std(0.058, 0.004, decimals=3)],
            ],
        )
        print("Markdown table:\n" + table)
        print("Single metric format:", fmt_mean_std(0.5, 0.0, decimals=2))

    print("Self-test completed successfully.")
