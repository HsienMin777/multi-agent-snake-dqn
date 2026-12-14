"""Tests for the learning components: TD targets (DQN vs Double DQN), optimisation, metrics, benchmark."""
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from agent import Agent, compute_td_targets
from app import benchmark, parse_args
from config import BATCH_SIZE, STATE_DIM
from metrics import MetricsLogger, RollingStats, load_metrics


class FixedQ(nn.Module):
    """Returns the same Q-values for every state."""

    def __init__(self, values):
        super().__init__()
        self.values = torch.tensor(values, dtype=torch.float32)

    def forward(self, x):
        return self.values.expand(x.shape[0], -1)


def test_dqn_vs_double_dqn_targets():
    policy = FixedQ([1.0, 5.0, 0.0])   # online net prefers action 1
    target = FixedQ([9.0, 2.0, 0.0])   # target net's max is action 0
    rewards = torch.tensor([[1.0]])
    next_states = torch.zeros(1, STATE_DIM)
    dones = torch.tensor([[0.0]])

    dqn = compute_td_targets(policy, target, rewards, next_states, dones, gamma=0.5, double=False)
    ddqn = compute_td_targets(policy, target, rewards, next_states, dones, gamma=0.5, double=True)

    assert dqn.item() == pytest.approx(1 + 0.5 * 9)    # max over the target net
    assert ddqn.item() == pytest.approx(1 + 0.5 * 2)   # target net evaluates the policy net's choice


def test_terminal_transitions_do_not_bootstrap():
    q = FixedQ([100.0, 100.0, 100.0])
    out = compute_td_targets(q, q, torch.tensor([[-50.0]]), torch.zeros(1, STATE_DIM), torch.tensor([[1.0]]))
    assert out.item() == -50.0


@pytest.mark.parametrize("double", [False, True])
def test_optimize_returns_finite_loss(double):
    torch.manual_seed(0)
    agent = Agent(double=double)
    assert agent.optimize() is None                     # not enough samples yet
    rng = np.random.default_rng(0)
    for _ in range(BATCH_SIZE):
        s = rng.integers(0, 2, STATE_DIM)
        agent.memory.push(s, int(rng.integers(0, 3)), float(rng.normal()), s, 0.0)
    loss = agent.optimize()
    assert loss is not None and math.isfinite(loss)


def test_rolling_stats_rates():
    stats = RollingStats(window=4)
    stats.record((1, -1), (False, True), (1, 0), (0.5, None))
    stats.record((3, -3), (False, False), (0, 1), (1.5, 2.0))
    snap = stats.snapshot()
    assert snap["food_per_1k"] == 500 and snap["blocks_per_1k"] == 500
    assert snap["deaths2_per_1k"] == 500 and snap["avg_reward1"] == 2
    assert snap["avg_loss1"] == 1.0 and snap["avg_loss2"] == 2.0


def test_metrics_logger_and_plot(tmp_path):
    stats = RollingStats(window=10)
    logger = MetricsLogger(str(tmp_path / "run.csv"))
    for step in (1000, 2000, 3000):
        stats.record((step / 1000, 0), (False, False), (1, 0))
        logger.log(step, 0.5, step // 1000, 0, stats)
    logger.close()

    rows = load_metrics(str(tmp_path / "run.csv"))
    assert [r["step"] for r in rows] == [1000, 2000, 3000]

    pytest.importorskip("matplotlib")
    # 在獨立行程中繪圖（與實際 CLI 相同），避免與 PyTorch 共用 OpenMP runtime
    import subprocess
    import sys
    from pathlib import Path
    metrics_cli = Path(__file__).resolve().parents[1] / "App" / "metrics.py"
    csv_path = str(tmp_path / "run.csv")
    subprocess.run([sys.executable, str(metrics_cli), csv_path, csv_path, "--labels", "dqn", "ddqn",
                    "-o", str(tmp_path / "curves.png")], check=True)
    assert (tmp_path / "curves.png").stat().st_size > 0


def test_benchmark_reports_rates():
    torch.manual_seed(0)
    result = benchmark({1: Agent(), 2: Agent()}, steps=300, eps=1.0, seed=1)
    assert result["steps"] == 300
    assert result["gatherer_deaths_per_1k"] > 0          # a random policy dies regularly
    assert set(result) >= {"food_per_1k", "kills_per_1k", "hunter_deaths_per_1k"}


def test_cli_validation():
    assert parse_args(["--double", "--fresh"]).double
    with pytest.raises(SystemExit):
        parse_args(["--benchmark", "100", "--fresh"])
    with pytest.raises(SystemExit):
        parse_args(["--eval", "--fresh"])
