"""Training / evaluation metrics: rolling statistics written to CSV, plus learning-curve plots.

Plotting is also a standalone command that never imports PyTorch:
    python metrics.py runs/dqn.csv runs/ddqn.csv --labels DQN "Double DQN" -o ../docs/learning_curves.png
(On Windows + Anaconda, loading PyTorch and matplotlib in one process can abort because both bring
their own OpenMP runtime; keeping them in separate processes avoids it.)
"""
import argparse
import csv
import os
from collections import deque

FIELDS = [
    "step", "epsilon",
    "score1", "score2",                       # cumulative session scores (food / blocks)
    "food_per_1k", "blocks_per_1k",           # rate over the last window
    "deaths1_per_1k", "deaths2_per_1k",
    "avg_reward1", "avg_reward2",
    "avg_loss1", "avg_loss2",
]


class RollingStats:
    """Per-step events over a sliding window of `window` steps."""

    def __init__(self, window=1000):
        self.window = window
        self.rewards = {1: deque(maxlen=window), 2: deque(maxlen=window)}
        self.deaths = {1: deque(maxlen=window), 2: deque(maxlen=window)}
        self.losses = {1: deque(maxlen=window), 2: deque(maxlen=window)}
        self.score_deltas = {1: deque(maxlen=window), 2: deque(maxlen=window)}

    def record(self, rewards, deaths, score_deltas, losses=(None, None)):
        for i, snake_id in enumerate((1, 2)):
            self.rewards[snake_id].append(rewards[i])
            self.deaths[snake_id].append(int(deaths[i]))
            self.score_deltas[snake_id].append(score_deltas[i])
            if losses[i] is not None:
                self.losses[snake_id].append(losses[i])

    @staticmethod
    def _mean(values):
        return sum(values) / len(values) if values else 0.0

    def per_1k(self, values):
        return 1000 * sum(values) / len(values) if values else 0.0

    def snapshot(self):
        return {
            "food_per_1k": self.per_1k(self.score_deltas[1]),
            "blocks_per_1k": self.per_1k(self.score_deltas[2]),
            "deaths1_per_1k": self.per_1k(self.deaths[1]),
            "deaths2_per_1k": self.per_1k(self.deaths[2]),
            "avg_reward1": self._mean(self.rewards[1]),
            "avg_reward2": self._mean(self.rewards[2]),
            "avg_loss1": self._mean(self.losses[1]),
            "avg_loss2": self._mean(self.losses[2]),
        }


class MetricsLogger:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
        self._writer.writeheader()

    def log(self, step, epsilon, score1, score2, stats):
        row = {"step": step, "epsilon": round(epsilon, 4), "score1": score1, "score2": score2}
        row.update({k: round(v, 4) for k, v in stats.snapshot().items()})
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        self._file.close()


def load_metrics(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def plot_metrics(paths, out_path, labels=None):
    """Plot learning curves for one or more runs (e.g. DQN vs Double DQN) into a single PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = labels or [os.path.splitext(os.path.basename(p))[0] for p in paths]
    panels = [
        ("food_per_1k", "Gatherer: food / 1k steps"),
        ("blocks_per_1k", "Hunter: blocks / 1k steps"),
        ("deaths1_per_1k", "Gatherer: deaths / 1k steps"),
        ("avg_loss1", "Gatherer: TD loss"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for path, label in zip(paths, labels):
        rows = load_metrics(path)
        steps = [r["step"] for r in rows]
        for ax, (key, title) in zip(axes.flat, panels):
            ax.plot(steps, [r[key] for r in rows], label=label, linewidth=1.6)
            ax.set_title(title)
            ax.set_xlabel("environment step")
            ax.grid(alpha=0.3)
    if len(paths) > 1:
        axes.flat[0].legend()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plot learning curves from metrics CSV files.")
    parser.add_argument("csv", nargs="+")
    parser.add_argument("-o", "--out", default="learning_curves.png")
    parser.add_argument("--labels", nargs="+")
    args = parser.parse_args(argv)
    if args.labels and len(args.labels) != len(args.csv):
        parser.error("--labels needs one label per CSV file")
    print(f"Saved {plot_metrics(args.csv, args.out, args.labels)}")


if __name__ == "__main__":
    main()
