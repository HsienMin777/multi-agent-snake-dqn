"""Entry point: train or watch the Gatherer (S1) vs. Hunter (S2) DQN agents.

Examples:
    python app.py                      # 接續訓練，並顯示畫面
    python app.py --fresh              # 從頭訓練
    python app.py --eval               # 只觀看訓練好的 agent (保留 5% 隨機性)，不訓練也不存檔
    python app.py --no-render --steps 100000   # 不顯示畫面，全速訓練
    python app.py --fresh --double --no-render  # 以 Double DQN 從頭訓練
    python app.py --benchmark 20000            # 無畫面評估目前權重，輸出對戰統計
    python app.py --plot runs/dqn.csv runs/ddqn.csv   # 畫學習曲線比較（等同 python metrics.py ...）
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

from agent import Agent
from config import (DEFAULT_FPS, DEFAULT_SEED, DEFAULT_STEPS, EPS_DECAY_FRACTION,
                    EPS_END, EPS_FINETUNE, EPS_START, TARGET_UPDATE_FREQ,
                    TRAIN_EVERY, TRAIN_START)
from env import MultiSnakeGameAI
from metrics import MetricsLogger, RollingStats

LOG_INTERVAL = 1000

# 權重檔固定放在 app.py 旁邊，不受執行時工作目錄影響
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINTS = {
    1: os.path.join(SCRIPT_DIR, "agent1_dqn.pth"),
    2: os.path.join(SCRIPT_DIR, "agent2_dqn.pth"),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Multi-agent Snake DQN: Gatherer vs. Hunter")
    parser.add_argument("--eval", action="store_true",
                        help="watch the saved agents play, no training or saving")
    parser.add_argument("--eval-eps", type=float, default=EPS_FINETUNE,
                        help=f"epsilon used in --eval mode (default: {EPS_FINETUNE}); "
                             "0 is fully greedy but tends to lock both agents into a repeating loop")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore saved checkpoints and train from scratch with decaying epsilon")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help=f"number of environment steps in this session (default: {DEFAULT_STEPS})")
    parser.add_argument("--no-render", action="store_true",
                        help="run headless at full speed (no window)")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS,
                        help=f"frame rate cap when rendering (default: {DEFAULT_FPS})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"random seed for reproducibility (default: {DEFAULT_SEED})")
    parser.add_argument("--double", action="store_true",
                        help="use Double DQN targets (reduces Q-value over-estimation)")
    parser.add_argument("--log", metavar="CSV",
                        help="write rolling metrics every 1000 steps (default when training: runs/<timestamp>.csv)")
    parser.add_argument("--benchmark", type=int, metavar="STEPS",
                        help="headless evaluation of the saved agents for STEPS steps; prints JSON stats")
    parser.add_argument("--plot", nargs="+", metavar="CSV",
                        help="plot learning curves from one or more metrics CSV files and exit")
    parser.add_argument("--plot-out", default="docs/learning_curves.png", help="output image for --plot")
    args = parser.parse_args(argv)
    if args.eval and args.fresh:
        parser.error("--eval and --fresh cannot be used together")
    if args.benchmark is not None and (args.fresh or args.benchmark <= 0):
        parser.error("--benchmark needs a positive step count and saved checkpoints (no --fresh)")
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_checkpoints(agents):
    for snake_id, agent in agents.items():
        path = CHECKPOINTS[snake_id]
        if not os.path.exists(path):
            print(f"Agent {snake_id}: no checkpoint at {path}, starting from scratch")
            continue
        try:
            agent.load(path)
            print(f"Agent {snake_id}: loaded {path}")
        except (RuntimeError, OSError) as e:
            print(f"Agent {snake_id}: failed to load {path} ({e}), starting from scratch")


def epsilon_at(step, total_steps, fresh):
    """從頭訓練：epsilon 在前 EPS_DECAY_FRACTION 的步數內線性下降；接續訓練：固定低值。"""
    if not fresh:
        return EPS_FINETUNE
    progress = min(1.0, step / (total_steps * EPS_DECAY_FRACTION))
    return EPS_START - (EPS_START - EPS_END) * progress


def benchmark(agents, steps, eps=EPS_FINETUNE, seed=DEFAULT_SEED):
    """Headless evaluation: play `steps` steps without learning and return per-1k-step statistics."""
    set_seed(seed)
    env = MultiSnakeGameAI(render=False, max_steps=steps)
    state1, state2 = env.reset_all()
    deaths = {1: 0, 2: 0}
    for _ in range(steps):
        a1 = agents[1].select_action(state1, eps)
        a2 = agents[2].select_action(state2, eps)
        state1, state2, r1, r2, d1, d2 = env.play_step(a1, a2)
        deaths[1] += int(d1)
        deaths[2] += int(d2)
    env.close()
    per_1k = lambda n: round(1000 * n / steps, 2)  # noqa: E731
    return {
        "steps": steps,
        "epsilon": eps,
        "gatherer_food": env.score1,
        "hunter_kills": env.score2,
        "food_per_1k": per_1k(env.score1),
        "kills_per_1k": per_1k(env.score2),
        "gatherer_deaths_per_1k": per_1k(deaths[1]),
        "hunter_deaths_per_1k": per_1k(deaths[2]),
    }


def run(args):
    if args.plot:
        # matplotlib runs in its own process so it never shares an OpenMP runtime with PyTorch
        import subprocess
        import sys
        metrics_cli = os.path.join(SCRIPT_DIR, "metrics.py")
        subprocess.run([sys.executable, metrics_cli, *args.plot, "-o", args.plot_out], check=True)
        return

    set_seed(args.seed)
    agents = {1: Agent(double=args.double), 2: Agent(double=args.double)}
    if not args.fresh:
        load_checkpoints(agents)

    if args.benchmark:
        print(json.dumps(benchmark(agents, args.benchmark, args.eval_eps, args.seed), indent=2))
        return

    training = not args.eval
    env = MultiSnakeGameAI(render=not args.no_render, fps=args.fps, max_steps=args.steps)

    log_path = args.log or (os.path.join("runs", time.strftime("%Y%m%d_%H%M%S") + ".csv") if training else None)
    logger = MetricsLogger(log_path) if log_path else None
    stats = RollingStats(window=LOG_INTERVAL)

    mode = "Evaluation" if args.eval else ("New training" if args.fresh else "Continued training")
    algo = "Double DQN" if args.double else "DQN"
    print(f"Mode: {mode} | Algorithm: {algo} | Steps: {args.steps} | Seed: {args.seed}"
          + (f" | Metrics: {log_path}" if logger else ""))

    state1, state2 = env.reset_all()

    for step in range(1, args.steps + 1):
        eps = args.eval_eps if args.eval else epsilon_at(step, args.steps, args.fresh)

        action1 = agents[1].select_action(state1, eps)
        action2 = agents[2].select_action(state2, eps)

        scores_before = (env.score1, env.score2)
        next_state1, next_state2, reward1, reward2, dead1, dead2 = env.play_step(action1, action2)
        losses = (None, None)

        if training:
            # 死亡的那一步視為該 agent 的 terminal transition
            agents[1].memory.push(state1, action1, reward1, next_state1, float(dead1))
            agents[2].memory.push(state2, action2, reward2, next_state2, float(dead2))

            if step > TRAIN_START and step % TRAIN_EVERY == 0:
                losses = (agents[1].optimize(), agents[2].optimize())

            if step % TARGET_UPDATE_FREQ == 0:
                agents[1].sync_target()
                agents[2].sync_target()

        state1, state2 = next_state1, next_state2
        stats.record((reward1, reward2), (dead1, dead2),
                     (env.score1 - scores_before[0], env.score2 - scores_before[1]), losses)

        if step % LOG_INTERVAL == 0:
            snap = stats.snapshot()
            print(f"Step: {step}/{args.steps} | Score: {env.score1}-{env.score2} | Eps: {eps:.2f} | "
                  f"food/1k {snap['food_per_1k']:.1f} | blocks/1k {snap['blocks_per_1k']:.1f}")
            if logger:
                logger.log(step, eps, env.score1, env.score2, stats)

        if env.quit_requested:
            print("Window closed, stopping early.")
            break

    print(f"Final score  S1 (food): {env.score1} | S2 (blocks): {env.score2}")
    if logger:
        logger.close()

    if training:
        for snake_id, agent in agents.items():
            agent.save(CHECKPOINTS[snake_id])
        print("Models saved.")

    env.close()


if __name__ == "__main__":
    run(parse_args())
