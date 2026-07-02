"""
ddqn.py - the Double DQN agent.

Three pieces:
  QNetwork        : MLP  state_dim -> 128 -> 128 -> n_actions
  ReplayBuffer    : fixed-size ring of (s, a, r, s2, done, mask2) transitions
  DoubleDQNAgent  : online + target nets, masked eps-greedy action, Double DQN update

The single change that makes it *Double* DQN (van Hasselt et al., 2016) is in learn():
  a2 = argmax Q_online(s2)            # the ONLINE net selects the next action
  y  = r + gamma * Q_target(s2)[a2]   # the TARGET net scores it
This decoupling of selection from evaluation removes DQN's overestimation bias.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


# ---------- Q-network ----------
class QNetwork(nn.Module):
    def __init__(self, state_dim, n_actions, hidden=C.HIDDEN):
        super().__init__()
        layers, last = [], state_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        layers += [nn.Linear(last, n_actions)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------- replay buffer ----------
class ReplayBuffer:
    def __init__(self, capacity, state_dim, n_actions):
        self.cap = capacity
        self.size = 0
        self.ptr = 0
        self.s = np.zeros((capacity, state_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.s2 = np.zeros((capacity, state_dim), np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.mask2 = np.zeros((capacity, n_actions), bool)   # legal actions of next state

    def push(self, s, a, r, s2, done, mask2):
        i = self.ptr
        self.s[i] = s
        self.a[i] = a
        self.r[i] = r
        self.s2[i] = s2
        self.done[i] = done
        self.mask2[i] = mask2
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch):
        idx = np.random.randint(0, self.size, batch)
        return (self.s[idx], self.a[idx], self.r[idx],
                self.s2[idx], self.done[idx], self.mask2[idx])

    def __len__(self):
        return self.size


# ---------- the agent ----------
class DoubleDQNAgent:
    def __init__(self, state_dim, n_actions, device="cpu"):
        self.n_actions = n_actions
        self.device = torch.device(device)
        self.online = QNetwork(state_dim, n_actions).to(self.device)
        self.target = QNetwork(state_dim, n_actions).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.opt = torch.optim.Adam(self.online.parameters(), lr=C.LR)
        self.buffer = ReplayBuffer(C.BUFFER_SIZE, state_dim, n_actions)
        self.learn_steps = 0

    # --- eps-greedy action with masking ---
    @torch.no_grad()
    def act(self, state, mask, eps):
        valid = np.where(mask)[0]                       # legal actions (wait always legal)
        if np.random.rand() < eps:
            return int(np.random.choice(valid))         # explore: random LEGAL action
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        q = self.online(s).squeeze(0).cpu().numpy()
        q[~np.asarray(mask, bool)] = -np.inf            # never pick an illegal action
        return int(q.argmax())

    # --- one Double DQN training step ---
    def learn(self):
        if len(self.buffer) < C.BATCH_SIZE:
            return None
        s, a, r, s2, done, mask2 = self.buffer.sample(C.BATCH_SIZE)
        dev = self.device
        s = torch.as_tensor(s, device=dev)
        a = torch.as_tensor(a, device=dev)
        r = torch.as_tensor(r, device=dev)
        s2 = torch.as_tensor(s2, device=dev)
        done = torch.as_tensor(done, device=dev)
        mask2 = torch.as_tensor(mask2, device=dev)

        q_sa = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)   # score of the move we made

        with torch.no_grad():
            q2_online = self.online(s2).clone()
            q2_online[~mask2] = -1e9                     # mask illegal next actions
            a2 = q2_online.argmax(1)                     # ONLINE selects
            q2_target = self.target(s2).gather(1, a2.unsqueeze(1)).squeeze(1)  # TARGET scores
            y = r + C.GAMMA * q2_target * (1.0 - done)   # if done: y = r

        loss = F.smooth_l1_loss(q_sa, y)                 # Huber
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.opt.step()

        self.learn_steps += 1
        if self.learn_steps % C.TARGET_SYNC == 0:
            self.target.load_state_dict(self.online.state_dict())   # refresh frozen net
        return float(loss.item())

    # --- save / load ---
    def save(self, path):
        torch.save(self.online.state_dict(), path)

    def load(self, path):
        self.online.load_state_dict(torch.load(path, map_location=self.device))
        self.target.load_state_dict(self.online.state_dict())


# ---------- smoke test: forward shapes + overfit a single transition ----------
if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
    SD, NA = 40, C.N_ACTIONS
    agent = DoubleDQNAgent(SD, NA)

    # forward shape check
    s = np.random.randn(SD).astype(np.float32)
    mask = np.ones(NA, bool)
    print("act() ->", agent.act(s, mask, eps=0.0))

    # overfit ONE fixed transition: q(s,a) should converge toward the target value
    s2 = np.random.randn(SD).astype(np.float32)
    a, r, done = 3, 5.0, 1.0           # terminal -> target y = r = 5.0
    for _ in range(500):
        agent.buffer.push(s, a, r, s2, done, np.ones(NA, bool))
    losses = [agent.learn() for _ in range(400)]
    q_final = agent.online(torch.as_tensor(s).unsqueeze(0)).detach().numpy()[0, a]
    print(f"overfit check: target=5.0  learned Q(s,a={a})={q_final:.2f}  "
          f"loss {losses[0]:.3f} -> {losses[-1]:.4f}")
