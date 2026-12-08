# WG-RL-04 Policy_Gradient_and_PPO

> Reinforcement-learning working group (Statera-Workshop) · Book: Vol30 Ch02 · Environments: CartPole, FrozenLake, HalfCheetah, InvertedPendulum, MountainCar, MountainCarContinuous

REINFORCE to A2C/A3C, TRPO and PPO, ICM and RND.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| F01 | REINFORCE | Policy Gradient → Monte-Carlo returns with a value baseline | [CartPole](CartPole/F01_REINFORCE.py)<br>[FrozenLake](FrozenLake/F01_REINFORCE.py)<br>[MountainCar](MountainCar/F01_REINFORCE.py)<br>[MountainCarContinuous](MountainCarContinuous/F01_REINFORCE.py) | Done | F-42, F(PG)-01 | V30 02_01 |
| F02 | Actor-Critic | F01 → one-step TD advantage | [CartPole](CartPole/F02_Actor_Critic.py)<br>[FrozenLake](FrozenLake/F02_Actor_Critic.py)<br>[MountainCar](MountainCar/F02_Actor_Critic.py)<br>[MountainCarContinuous](MountainCarContinuous/F02_Actor_Critic.py) | Done | F-44, F(PG)-02 | V30 02_02 |
| F03 | A2C | F02 → n-step advantage over rollouts | [CartPole](CartPole/F03_A2C.py)<br>[FrozenLake](FrozenLake/F03_A2C.py)<br>[MountainCar](MountainCar/F03_A2C.py)<br>[MountainCarContinuous](MountainCarContinuous/F03_A2C.py) | Done | F-43, F(Gym)-01, F(PG)-03 | V30 02_03 |
| F04 | A3C | F03 → asynchronous workers | planned: MountainCar, MountainCarCont, CartPole | Planned | F-45 | V30 02_04 |
| F05 | GAE | F03 → generalized advantage estimation | [CartPole](CartPole/F05_GAE.py)<br>[FrozenLake](FrozenLake/F05_GAE.py)<br>[HalfCheetah](HalfCheetah/F05_GAE.py)<br>[InvertedPendulum](InvertedPendulum/F05_GAE.py)<br>[MountainCarContinuous](MountainCarContinuous/F05_GAE.py) | Done | F-46.1, F(PG)-04 | V30 02_06 |
| F06 | TNPG | F05 → natural policy gradient | [CartPole](CartPole/F06_TNPG.py)<br>[FrozenLake](FrozenLake/F06_TNPG.py)<br>[HalfCheetah](HalfCheetah/F06_TNPG.py)<br>[InvertedPendulum](InvertedPendulum/F06_TNPG.py)<br>[MountainCarContinuous](MountainCarContinuous/F06_TNPG.py) | Done | F(PG)-05 | V30 02_05 |
| F07 | TRPO | F06 → KL trust region + line search | [CartPole](CartPole/F07_TRPO.py)<br>[FrozenLake](FrozenLake/F07_TRPO.py)<br>[HalfCheetah](HalfCheetah/F07_TRPO.py)<br>[InvertedPendulum](InvertedPendulum/F07_TRPO.py)<br>[MountainCarContinuous](MountainCarContinuous/F07_TRPO.py) | Done | F-47, F(PG)-06 | V30 02_05 |
| F08 | PPO | F07 (F03) → clipped surrogate + GAE | [CartPole](CartPole/F08_PPO.py)<br>[FrozenLake](FrozenLake/F08_PPO.py)<br>[HalfCheetah](HalfCheetah/F08_PPO.py)<br>[InvertedPendulum](InvertedPendulum/F08_PPO.py)<br>[MountainCar](MountainCar/F08_PPO.py)<br>[MountainCarContinuous](MountainCarContinuous/F08_PPO.py) | Done | F-46, F(Gym)-02, F(PG)-07 | V30 02_06 |
| G01 | ICM-PPO | F08 → curiosity bonus from forward/inverse model error | [MountainCar](MountainCar/G01_ICM_PPO.py)<br>[MountainCarContinuous](MountainCarContinuous/G01_ICM_PPO.py) | Done | G-01 | V30 02_07 |
| G02 | PPO-RND | F08 → random network distillation bonus | [MountainCar](MountainCar/G02_PPO_RND.py)<br>[MountainCarContinuous](MountainCarContinuous/G02_PPO_RND.py) | Done | G-02 | V30 02_07 |

9 of 10 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| A2C_CartPole | 5 | 4/5 | 450 | 426.690 | - |
| A2C_FrozenLake | 5 | 5/5 | 472 | 0.988 | - |
| A2C_MountainCar | 5 | 0/5 | - | -200.000 | - |
| A2C_MountainCarContinuous | 5 | 0/5 | - | -4.978 | - |
| Actor_Critic_CartPole | 5 | 0/5 | - | 97.420 | - |
| Actor_Critic_FrozenLake | 5 | 5/5 | 268 | 0.968 | - |
| Actor_Critic_MountainCar | 5 | 0/5 | - | -200.000 | - |
| Actor_Critic_MountainCarContinuous | 5 | 0/5 | - | -5.378 | - |
| GAE_CartPole | 5 | 5/5 | 720 | 486.600 | - |
| GAE_FrozenLake | 5 | 5/5 | 1666 | 0.990 | - |
| GAE_HalfCheetah | 5 | 0/5 | - | 684.091 | - |
| GAE_InvertedPendulum | 5 | 5/5 | 2027 | 905.602 | - |
| GAE_MountainCarContinuous | 5 | 5/5 | 501 | 92.068 | - |
| ICM_PPO_MountainCar | 5 | 5/5 | 1328 | -102.690 | - |
| ICM_PPO_MountainCarContinuous | 5 | 3/5 | 137 | 56.380 | - |
| PPO_CartPole | 5 | 5/5 | 382 | 500.000 | - |
| PPO_FrozenLake | 5 | 5/5 | 603 | 0.912 | - |
| PPO_HalfCheetah | 5 | 0/5 | - | 1672.101 | - |
| PPO_InvertedPendulum | 5 | 5/5 | 922 | 1000.000 | - |
| PPO_MountainCar | 5 | 5/5 | 2120 | -107.458 | - |
| PPO_MountainCarContinuous | 5 | 3/5 | 140 | 55.734 | - |
| PPO_RND_MountainCar | 5 | 5/5 | 1829 | -110.702 | - |
| PPO_RND_MountainCarContinuous | 5 | 3/5 | 148 | 50.616 | - |
| REINFORCE_CartPole | 5 | 5/5 | 560 | 488.324 | - |
| REINFORCE_FrozenLake | 5 | 5/5 | 415 | 0.992 | - |
| REINFORCE_MountainCar | 5 | 0/5 | - | -200.000 | - |
| REINFORCE_MountainCarContinuous | 5 | 4/5 | 982 | 90.404 | - |
| TNPG_CartPole | 5 | 5/5 | 413 | 500.000 | - |
| TNPG_FrozenLake | 5 | 5/5 | 1377 | 1.000 | - |
| TNPG_HalfCheetah | 5 | 0/5 | - | 990.118 | - |
| TNPG_InvertedPendulum | 5 | 5/5 | 1310 | 1000.000 | - |
| TNPG_MountainCarContinuous | 5 | 2/5 | 161 | 37.557 | - |
| TRPO_CartPole | 5 | 5/5 | 413 | 500.000 | - |
| TRPO_FrozenLake | 5 | 5/5 | 1377 | 1.000 | - |
| TRPO_HalfCheetah | 5 | 0/5 | - | 994.442 | - |
| TRPO_InvertedPendulum | 5 | 5/5 | 1756 | 1000.000 | - |
| TRPO_MountainCarContinuous | 5 | 3/5 | 146 | 56.405 | - |

Source: results/summary.csv; curves: results/curves/

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-04_Policy_Gradient_and_PPO
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### F01 REINFORCE

Parent: Policy Gradient · Change: Monte-Carlo returns with a value baseline

```text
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
```

### F02 Actor-Critic

Parent: F01 · Change: one-step TD advantage

```text
Input  : actor π(a | s; θ) (Categorical or Gaussian), critic V(s; φ)
Parameters : actor learning rate α_θ, critic learning rate α_φ, γ, entropy weight β_H   ◀
total_step ← 0
trial_step ← T
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1
    for t = 1, T do   (or while not done)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and the terminal signal d_t   ◀
        y_t ← r_t + γ (1 − d_t) V(s_{t+1}; φ),   A_t ← y_t − V(s_t; φ)   ◀
        Update the critic by a gradient step on Huber(V(s_t; φ) − y_t)   ◀
        Update the actor by a gradient step on − A_t log π(a_t | s_t; θ) − β_H H(π(· | s_t; θ))   ◀
        s_t ← s_{t+1}
    end for
end for
```

### F03 A2C

Parent: F02 · Change: n-step advantage over rollouts

```text
Input  : actor π(a | s; θ) (Categorical or Gaussian), critic V(s; φ)
Parameters : α_θ, α_φ, γ, β_H, rollout length L   ◀
total_step ← 0
trial_step ← T
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1
    for t = 1, T do   (or while not done)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1}, d_t and store them in the rollout   ◀
        if L steps are collected then   ◀
            R_t ← r_t + γ (1 − d_t) [R_{t+1}, or V(s_{t+1}; φ) at the rollout end / truncation],   A_t ← R_t − V(s_t; φ)
            Update the critic on (1/L) Σ_t Huber(V(s_t; φ) − R_t)   ◀
            Update the actor on − (1/L) Σ_t [A_t log π(a_t | s_t; θ) + β_H H_t];  clear the rollout   ◀
        s_t ← s_{t+1}
    end for
end for
```

### F05 GAE

Parent: F03 · Change: generalized advantage estimation

```text
Input  : actor π(a | s; θ) (Categorical or Gaussian), critic V(s; φ)
Parameters : α_θ, α_φ, γ, GAE λ, β_H, rollout length L   ◀
total_step ← 0
trial_step ← T
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1
    for t = 1, T do   (or while not done)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1}, d_t and store them in the rollout
        if L steps are collected then   ◀
            δ_t ← r_t + γ (1 − d_t) V(s_{t+1}) − V(s_t),   Â_t ← Σ_l (γλ)^l δ_{t+l} (cut at episode ends),   R̂_t ← Â_t + V(s_t)
            Update the critic on (1/L) Σ_t Huber(V(s_t; φ) − R̂_t)   ◀
            Update the actor on − (1/L) Σ_t [Â_t log π(a_t | s_t; θ) + β_H H_t];  clear the rollout   ◀
        s_t ← s_{t+1}
    end for
end for
```

### F06 TNPG

Parent: F05 · Change: natural policy gradient

```text
Input  : actor π(a | s; θ), critic V(s; φ)
Parameters : α_φ, γ, GAE λ, KL step size δ, conjugate-gradient iterations, damping, rollout length L   ◀
Initialize the rollout storage (s, a, r, s', d)
total_step ← 0
while total_step < num_steps do
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t, observe r_t, s_{t+1}, d_t and store them
        if the episode ended then reset the environment
    end for
    GAE: Â_t, R̂_t (as in PPO);  π_old ← π_θ   ◀
    g ← ∇_θ L(θ),  L(θ) = mean_t [π_θ(a_t | s_t) / π_old(a_t | s_t) Â_t]   ◀
    Solve F x = g by conjugate gradient (F = Hessian of mean KL(π_old ‖ π_θ)),  θ ← θ + √(2δ / xᵀF x) · x   ◀
    Update the critic for several epochs on (R̂_t − V(s_t; φ))²   ◀
    clear the rollout storage   ◀
end while
```

### F07 TRPO

Parent: F06 · Change: KL trust region + line search

```text
Input  : actor π(a | s; θ), critic V(s; φ)
Parameters : α_φ, γ, GAE λ, KL limit δ, CG iterations, damping, backtracking ratio, line-search steps, L   ◀
Initialize the rollout storage (s, a, r, s', d)
total_step ← 0
while total_step < num_steps do
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t, observe r_t, s_{t+1}, d_t and store them
        if the episode ended then reset the environment
    end for
    GAE: Â_t, R̂_t (as in PPO);  π_old ← π_θ   ◀
    g ← ∇_θ L(θ),  L(θ) = mean_t [π_θ(a_t | s_t) / π_old(a_t | s_t) Â_t]   ◀
    Solve F x = g by conjugate gradient,  full step Δ = √(2δ / xᵀF x) · x   ◀
        Backtracking line search: θ ← θ + b^k Δ for the smallest k with mean KL ≤ δ and L(θ) improved
    Update the critic for several epochs on (R̂_t − V(s_t; φ))²   ◀
    clear the rollout storage   ◀
end while
```

### F08 PPO

Parent: F07 (F03) · Change: clipped surrogate + GAE

```text
Input  : actor π(a | s; θ), critic V(s; φ)
Parameters : α_θ, α_φ, γ, GAE λ, clip ε, epochs K, minibatch size |B|, rollout length L, β_H   ◀
Initialize the rollout storage (s, a, r, s', d)   ◀
total_step ← 0
while total_step < num_steps do   ◀
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)   ◀
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t, observe r_t, s_{t+1}, d_t and store them
        if the episode ended then reset the environment
    end for
    δ_t ← r_t + γ (1 − d_t) V(s_{t+1}) − V(s_t),   Â_t ← Σ_l (γλ)^l δ_{t+l},   R̂_t ← Â_t + V(s_t);   π_old ← π_θ   ◀
    for epoch = 1, K do, for each random minibatch B of the rollout   ◀
        Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)   ◀
        Update the critic on mean (R̂_t − V(s_t; φ))²
    end for;  clear the rollout storage
end while
```

### G01 ICM-PPO

Parent: F08 · Change: curiosity bonus from forward/inverse model error

```text
Input  : actor π(a | s; θ), critic V(s; φ)
Parameters : PPO parameters + feature encoder φ, forward model f, inverse model g, scale η, weight β   ◀
Initialize the rollout storage (s, a, r, s', d)
total_step ← 0
while total_step < num_steps do
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t, observe r_t, s_{t+1}, d_t and store them
        if the episode ended then reset the environment
    end for
    r_t ← r_t + η · ½ ‖f(φ(s_t), a_t) − φ(s_{t+1})‖²   (forward-model error in the ICM feature space)   ◀
    δ_t ← r_t + γ (1 − d_t) V(s_{t+1}) − V(s_t),   Â_t ← Σ_l (γλ)^l δ_{t+l},   R̂_t ← Â_t + V(s_t);   π_old ← π_θ
    for epoch = 1, K do, for each random minibatch B of the rollout
        Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)
        Update the critic on mean (R̂_t − V(s_t; φ))²
        Update the ICM on (1 − β) L_inverse(g(φ(s), φ(s')), a) + β L_forward   ◀
    end for;  clear the rollout storage
end while
```

### G02 PPO-RND

Parent: F08 · Change: random network distillation bonus

```text
Input  : actor π(a | s; θ), critic V(s; φ)
Parameters : PPO parameters + fixed random target network f, predictor f̂, scale c, running observation normalization   ◀
Initialize the rollout storage (s, a, r, s', d)
total_step ← 0
while total_step < num_steps do
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t, observe r_t, s_{t+1}, d_t and store them
        if the episode ended then reset the environment
    end for
    r_t ← r_t + c · ‖f̂(s_{t+1}) − f(s_{t+1})‖² / σ_int   (prediction error, normalized by its running std)   ◀
    δ_t ← r_t + γ (1 − d_t) V(s_{t+1}) − V(s_t),   Â_t ← Σ_l (γλ)^l δ_{t+l},   R̂_t ← Â_t + V(s_t);   π_old ← π_θ
    for epoch = 1, K do, for each random minibatch B of the rollout
        Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)
        Update the critic on mean (R̂_t − V(s_t; φ))²
        Update the predictor f̂ on ‖f̂(s') − f(s')‖²   ◀
    end for;  clear the rollout storage
end while
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).
