# -*- coding: utf-8 -*-
"""F01. REINFORCE  ·  MountainCarContinuous   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Policy Gradient  →  REINFORCE
바뀐 것   : Monte-Carlo 반환, V baseline
게임     : MountainCarContinuous-v0 
실행     : python MountainCarContinuous/F01_REINFORCE.py --seed 10          (결과: runs/REINFORCE_MountainCarContinuous/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — REINFORCE   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : actor π(a | s; θ) (Categorical or Gaussian), critic V(s; φ)
Parameters : α_θ, α_φ (baseline), γ, β_H
total_step ← 0
trial_step ← T
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1
    for t = 1, T do   (or while not done)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1}, d_t and store (s_t, a_t, r_t)
        s_t ← s_{t+1}
    end for
    G_t ← Σ_{k≥t} γ^(k−t) r_k,   A_t ← G_t − V(s_t; φ)   (Monte-Carlo return)
    Update the actor on − (1/T) Σ_t [A_t log π(a_t | s_t; θ) + β_H H_t]
    Update the baseline on (1/T) Σ_t Huber(V(s_t; φ) − G_t)
end for
"""

import argparse
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical, Normal, kl_divergence


NAME = "REINFORCE_MountainCarContinuous"
ENV_ID = "MountainCarContinuous-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=1000000, hidden=64, lr_actor=0.0003, lr_critic=0.001,
    gamma=0.99, entropy_weight=0.01, eval_interval=20000, eval_episodes=10,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """MountainCar·Acrobot·Taxi: 목표 도달 = terminated."""
    return bool(terminated)


class ObsEncoder(nn.Module):
    """연속 관측 → observation_space의 low/high로 [-1, 1] 정규화. 범위가 ±∞인 차원은 그대로 둔다."""

    def __init__(self, space):
        super().__init__()
        low = torch.as_tensor(space.low, dtype=torch.float32)
        high = torch.as_tensor(space.high, dtype=torch.float32)
        finite = torch.isfinite(low) & torch.isfinite(high)
        self.register_buffer("center", torch.where(finite, (high + low) / 2, torch.zeros_like(low)))
        self.register_buffer("scale", torch.where(finite, (high - low) / 2, torch.ones_like(low)))
        self.out_dim = int(space.shape[0])

    def forward(self, x):
        return (x.float() - self.center) / self.scale


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# 신경망 정의 (의사코드 Input): actor π(a|s;θ), critic V(s;φ)
# ======================================================================
class Actor(nn.Module):
    """연속 행동: Gaussian(평균 = 신경망 출력, 학습되는 log σ). 실행 때 행동 범위로 clip."""

    def __init__(self, obs_space, act_space, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        out = int(act_space.shape[0])
        self.log_std = nn.Parameter(torch.zeros(out))
        self.body = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))

    def dist(self, x):
        h = self.body(self.enc(x))
        return Normal(h, self.log_std.exp().expand_as(h))

    def log_prob(self, d, a):
        return d.log_prob(a).sum(-1)

    def entropy(self, d):
        return d.entropy().sum(-1)


class Critic(nn.Module):
    def __init__(self, obs_space, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        self.body = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.body(self.enc(x)).squeeze(-1)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    act_dtype = torch.float32
    to_env = lambda a: np.clip(a, env.action_space.low, env.action_space.high).astype(np.float32)

    # [PC] Input  : actor π(a | s; θ) (Categorical or Gaussian), critic V(s; φ)
    actor = Actor(env.observation_space, env.action_space, cfg["hidden"]).to(device)
    critic = Critic(env.observation_space, cfg["hidden"]).to(device)
    # [PC] Parameters : α_θ, α_φ (baseline), γ, β_H
    opt_actor = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_critic = optim.Adam(critic.parameters(), lr=cfg["lr_critic"])
    gamma, beta_h = cfg["gamma"], cfg["entropy_weight"]

    def step_opt(opt, net, loss):
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()

    @torch.no_grad()
    def act_greedy(s_obs):
        d = actor.dist(to_t([s_obs], device))
        return to_env(d.mean[0].cpu().numpy())

    next_eval = cfg["eval_interval"]
    # [PC] total_step ← 0
    total_step = 0
    # [PC] trial_step ← T
    T = env.spec.max_episode_steps
    # [PC] for episode = 1, M do
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC] done ← False
        done, ep_return = False, 0.0
        # [PC] Reset the environment and observe s_1
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        traj_s, traj_a, traj_r = [], [], []
        # [PC] for t = 1, T do   (or while not done)
        for t in range(1, T + 1):
            # [PC] Sample a_t ~ π(· | s_t; θ)
            with torch.no_grad():
                a = actor.dist(to_t([s], device)).sample()[0].cpu().numpy()
            # [PC] Execute a_t in the environment
            s2, r, terminated, truncated, _ = env.step(to_env(a))
            # [PC] Observe r_t, s_{t+1}, d_t and store (s_t, a_t, r_t)
            traj_s.append(s)
            traj_a.append(a)
            traj_r.append(float(r))
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            # [PC] s_t ← s_{t+1}
            s = s2
            if done or total_step >= total_steps:
                break
        # [PC] G_t ← Σ_{k≥t} γ^(k−t) r_k,   A_t ← G_t − V(s_t; φ)   (Monte-Carlo return)
        G, returns = 0.0, []
        for r_ in reversed(traj_r):
            G = r_ + gamma * G
            returns.append(G)
        returns = to_t(returns[::-1], device)
        sb, ab = to_t(traj_s, device), to_t(np.asarray(traj_a), device, act_dtype)
        with torch.no_grad():
            adv = returns - critic(sb)
        # [PC] Update the actor on − (1/T) Σ_t [A_t log π(a_t | s_t; θ) + β_H H_t]
        d = actor.dist(sb)
        step_opt(opt_actor, actor, -(adv * actor.log_prob(d, ab)).mean() - beta_h * actor.entropy(d).mean())
        # [PC] Update the baseline on (1/T) Σ_t Huber(V(s_t; φ) − G_t)
        step_opt(opt_critic, critic, F.smooth_l1_loss(critic(sb), returns))
        rec.episode(total_step, ep_return, len(traj_r), is_success(terminated, r))
        if total_step >= next_eval:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
            next_eval += cfg["eval_interval"]
    env.close()
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, os.path.join(out_dir, "model.pt"))
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

