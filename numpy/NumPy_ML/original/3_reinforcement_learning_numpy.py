"""
3. REINFORCEMENT LEARNING (RL), written from scratch with NumPy only.
Section numbers match AI_ML_DL_RL_Outline.docx.

Run everything:        python 3_reinforcement_learning_numpy.py
Run one section:       python 3_reinforcement_learning_numpy.py 3.5    (model-free methods)

Needs: numpy only.
Skipped because the code is too big for a short example: PPO, TRPO, DDPG, TD3, SAC, AlphaZero/MuZero.

Most examples use the same tiny "GridWorld":
    S . . .        S = start, G = goal (+10), X = pit (-10), every step costs -1
    . X . X        The agent must learn the shortest safe path from S to G.
    . . . X
    X . . G
"""
import sys

import numpy as np

np.random.seed(0)
EXAMPLES = {}


def example(number, name):
    def wrap(func):
        EXAMPLES[number] = (name, func)
        return func
    return wrap


# ---------- the environment ----------
class GridWorld:
    LAYOUT = ["S...",
              ".X.X",
              "...X",
              "X..G"]
    ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
    ARROWS = "^v<>"

    def __init__(self):
        self.size = len(self.LAYOUT)
        self.n_states = self.size ** 2
        self.n_actions = 4

    def cell(self, state):
        return self.LAYOUT[state // self.size][state % self.size]

    def reset(self):
        self.state = 0
        return self.state

    def transition(self, state, action):
        """Returns (next_state, reward, done). Deterministic, so DP can use it as a model."""
        r, c = divmod(state, self.size)
        dr, dc = self.ACTIONS[action]
        r, c = min(max(r + dr, 0), self.size - 1), min(max(c + dc, 0), self.size - 1)
        nxt = r * self.size + c
        if self.cell(nxt) == "G":
            return nxt, 10.0, True
        if self.cell(nxt) == "X":
            return nxt, -10.0, True
        return nxt, -1.0, False

    def step(self, action):
        self.state, reward, done = self.transition(self.state, action)
        return self.state, reward, done

    def show_policy(self, policy):
        for r in range(self.size):
            row = ""
            for c in range(self.size):
                s = r * self.size + c
                row += f" {self.cell(s) if self.cell(s) in 'XG' else self.ARROWS[policy[s]]}"
            print("     " + row)

    def run_policy(self, policy, max_steps=20):
        s, total, path = self.reset(), 0.0, [0]
        for _ in range(max_steps):
            s, reward, done = self.step(policy[s])
            total, path = total + reward, path + [s]
            if done:
                break
        print(f"    Path taken: {path}   total reward = {total:.0f}  (best possible = 5)")


def epsilon_greedy(Q, state, epsilon):
    """Explore with probability epsilon, otherwise exploit the best known action."""
    if np.random.random() < epsilon:
        return np.random.randint(Q.shape[1])
    return int(np.argmax(Q[state]))


def show_result(env, Q_or_policy):
    policy = Q_or_policy if Q_or_policy.ndim == 1 else Q_or_policy.argmax(1)
    print("    Learned policy (arrows = best action):")
    env.show_policy(policy)
    env.run_policy(policy)


# ============================================================
# 3.3  MULTI-ARMED BANDITS: 4 slot machines with hidden win rates
# ============================================================
TRUE_RATES = [0.2, 0.5, 0.75, 0.4]  # machine 2 is best, but the agent doesn't know that


def run_bandit(choose, rounds=2000):
    counts, wins = np.zeros(4), np.zeros(4)
    for t in range(1, rounds + 1):
        arm = choose(counts, wins, t)
        reward = np.random.random() < TRUE_RATES[arm]
        counts[arm] += 1
        wins[arm] += reward
    print(f"    Plays per machine = {counts.astype(int).tolist()}  total wins = {int(wins.sum())} of {rounds}")
    print(f"    (Best machine is #2 with a 75% win rate; perfect play wins about {int(0.75 * rounds)})")


@example("3.3.1", "Epsilon-Greedy")
def bandit_epsilon_greedy():
    def choose(counts, wins, t):
        if np.random.random() < 0.1 or counts.min() == 0:
            return np.random.randint(4)
        return int(np.argmax(wins / counts))
    run_bandit(choose)


@example("3.3.2", "UCB (Upper Confidence Bound)")
def bandit_ucb():
    def choose(counts, wins, t):
        if counts.min() == 0:
            return int(np.argmin(counts))
        return int(np.argmax(wins / counts + np.sqrt(2 * np.log(t) / counts)))  # average + "bonus for uncertainty"
    run_bandit(choose)


@example("3.3.3", "Thompson Sampling")
def bandit_thompson():
    def choose(counts, wins, t):
        return int(np.argmax(np.random.beta(wins + 1, counts - wins + 1)))  # sample a plausible rate for each machine
    run_bandit(choose)


# ============================================================
# 3.4  DYNAMIC PROGRAMMING (the agent knows the rules of the grid)
# ============================================================
def q_from_values(env, V, gamma):
    Q = np.zeros((env.n_states, env.n_actions))
    for s in range(env.n_states):
        for a in range(env.n_actions):
            nxt, reward, done = env.transition(s, a)
            Q[s, a] = reward + (0 if done else gamma * V[nxt])  # Bellman equation
    return Q


@example("3.4.1", "Policy Iteration")
def policy_iteration():
    env, gamma = GridWorld(), 0.9
    policy = np.zeros(env.n_states, dtype=int)
    for iteration in range(1, 50):
        V = np.zeros(env.n_states)
        for _ in range(100):  # policy evaluation
            V = np.array([q_from_values(env, V, gamma)[s, policy[s]] for s in range(env.n_states)])
        new_policy = q_from_values(env, V, gamma).argmax(1)  # policy improvement
        if np.array_equal(new_policy, policy):
            break
        policy = new_policy
    print(f"    Converged after {iteration} iterations")
    show_result(env, policy)


@example("3.4.2", "Value Iteration")
def value_iteration():
    env, gamma = GridWorld(), 0.9
    V = np.zeros(env.n_states)
    for sweep in range(1, 100):
        new_V = q_from_values(env, V, gamma).max(1)
        if np.abs(new_V - V).max() < 1e-6:
            break
        V = new_V
    print(f"    Converged after {sweep} sweeps. State values:")
    for row in V.reshape(env.size, env.size):
        print("      " + "".join(f"{v:7.2f}" for v in row))
    show_result(env, q_from_values(env, V, gamma))


# ============================================================
# 3.5  MODEL-FREE METHODS (the agent learns only by trying)
# ============================================================
@example("3.5.1", "Monte Carlo Control")
def monte_carlo():
    env, gamma = GridWorld(), 0.9
    Q, visits = np.zeros((env.n_states, env.n_actions)), np.zeros((env.n_states, env.n_actions))
    for episode in range(3000):
        s, done, history = env.reset(), False, []
        while not done and len(history) < 50:
            a = epsilon_greedy(Q, s, epsilon=0.2)
            nxt, reward, done = env.step(a)
            history.append((s, a, reward))
            s = nxt
        G = 0.0
        for s, a, reward in reversed(history):  # learn only after the episode ends
            G = reward + gamma * G
            visits[s, a] += 1
            Q[s, a] += (G - Q[s, a]) / visits[s, a]  # running average of returns
    show_result(env, Q)


@example("3.5.2", "TD(0) (Temporal Difference) prediction")
def td_zero():
    env, gamma, alpha = GridWorld(), 0.9, 0.1
    V = np.zeros(env.n_states)
    for _ in range(3000):  # evaluate a random-walk policy
        s, done = env.reset(), False
        while not done:
            nxt, reward, done = env.step(np.random.randint(4))
            V[s] += alpha * (reward + (0 if done else gamma * V[nxt]) - V[s])  # learn after EVERY step
            s = nxt
    print("    Value of each square under a RANDOM policy (most squares are bad):")
    for row in V.reshape(env.size, env.size):
        print("      " + "".join(f"{v:7.2f}" for v in row))


@example("3.5.3", "SARSA (State-Action-Reward-State-Action)")
def sarsa():
    env, gamma, alpha = GridWorld(), 0.9, 0.1
    Q = np.zeros((env.n_states, env.n_actions))
    for _ in range(3000):
        s, done = env.reset(), False
        a = epsilon_greedy(Q, s, 0.1)
        while not done:
            nxt, reward, done = env.step(a)
            next_a = epsilon_greedy(Q, nxt, 0.1)
            Q[s, a] += alpha * (reward + (0 if done else gamma * Q[nxt, next_a]) - Q[s, a])  # uses the action it WILL take
            s, a = nxt, next_a
    show_result(env, Q)


@example("3.5.4", "Q-Learning")
def q_learning():
    env, gamma, alpha = GridWorld(), 0.9, 0.1
    Q = np.zeros((env.n_states, env.n_actions))
    for _ in range(3000):
        s, done = env.reset(), False
        while not done:
            a = epsilon_greedy(Q, s, 0.1)
            nxt, reward, done = env.step(a)
            Q[s, a] += alpha * (reward + (0 if done else gamma * Q[nxt].max()) - Q[s, a])  # uses the BEST next action
            s = nxt
    show_result(env, Q)


# ============================================================
# 3.6  DEEP REINFORCEMENT LEARNING (a neural network replaces the Q table)
# ============================================================
class TinyQNet:
    """Two-layer neural network with hand-written backpropagation: one-hot state -> 4 Q-values."""
    def __init__(self, n_in, hidden=32, n_out=4, seed=0):
        r = np.random.default_rng(seed)
        self.W1, self.b1 = r.normal(0, np.sqrt(2 / n_in), (n_in, hidden)), np.zeros(hidden)
        self.W2, self.b2 = r.normal(0, np.sqrt(2 / hidden), (hidden, n_out)), np.zeros(n_out)

    def forward(self, X):
        self.X, self.Z = X, X @ self.W1 + self.b1
        self.H = np.maximum(0, self.Z)
        return self.H @ self.W2 + self.b2

    def train_step(self, X, actions, targets, lr=0.05):
        Q = self.forward(X)
        rows = np.arange(len(X))
        grad = np.zeros_like(Q)
        grad[rows, actions] = 2 * (Q[rows, actions] - targets) / len(X)  # only the actions taken have errors
        dH = (grad @ self.W2.T) * (self.Z > 0)
        self.W2 -= lr * self.H.T @ grad
        self.b2 -= lr * grad.sum(0)
        self.W1 -= lr * self.X.T @ dH
        self.b1 -= lr * dH.sum(0)

    def copy_from(self, other):
        self.W1, self.b1, self.W2, self.b2 = other.W1.copy(), other.b1.copy(), other.W2.copy(), other.b2.copy()


@example("3.6.1", "DQN (Deep Q-Network) with experience replay and a target network")
def dqn():
    r = np.random.default_rng(0)
    env, gamma = GridWorld(), 0.9
    n = env.n_states
    one_hot = np.eye(n)
    q_net, target_net = TinyQNet(n), TinyQNet(n)
    target_net.copy_from(q_net)
    replay = []  # experience replay buffer
    for episode in range(600):
        s, done, steps = env.reset(), False, 0
        epsilon = max(0.05, 1 - episode / 300)  # explore a lot at first, less later
        while not done and steps < 50:
            a = r.integers(4) if r.random() < epsilon else int(q_net.forward(one_hot[[s]]).argmax())
            nxt, reward, done = env.step(a)
            replay.append((s, a, reward, nxt, float(done)))
            s, steps = nxt, steps + 1
            if len(replay) >= 64:
                batch = np.array([replay[i] for i in r.choice(len(replay), 64)])
                states, actions, rewards, nexts, dones = batch.T
                states, actions, nexts = states.astype(int), actions.astype(int), nexts.astype(int)
                targets = rewards + gamma * target_net.forward(one_hot[nexts]).max(1) * (1 - dones)
                q_net.train_step(one_hot[states], actions, targets)
        if episode % 20 == 0:
            target_net.copy_from(q_net)  # refresh the target network
    show_result(env, q_net.forward(one_hot))


@example("3.6.3", "REINFORCE (policy gradient) with a softmax policy")
def reinforce():
    r = np.random.default_rng(0)
    env, gamma = GridWorld(), 0.9
    theta = np.zeros((env.n_states, env.n_actions))  # action preferences for each square
    baseline = np.zeros(env.n_states)  # average return from each square: "better or worse than usual?"
    for episode in range(3000):
        s, done, history = env.reset(), False, []
        while not done and len(history) < 30:
            p = np.exp(theta[s] - theta[s].max())
            p /= p.sum()
            a = r.choice(4, p=p)
            nxt, reward, done = env.step(a)
            history.append((s, a, reward, p))
            s = nxt
        G = 0.0
        for s, a, reward, p in reversed(history):
            G = reward + gamma * G
            advantage = G - baseline[s]
            baseline[s] += 0.05 * advantage
            grad_log_pi = -p
            grad_log_pi[a] += 1  # gradient of log(softmax) = one_hot(action) - probabilities
            # make better-than-usual actions more likely; a small step stops it locking in too early
            theta[s] += 0.02 * advantage * grad_log_pi
    show_result(env, theta.argmax(1))


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    selected = [n for n in EXAMPLES if n == prefix or n.startswith(prefix + ".") or not prefix]
    if not selected:
        print(f"No example numbered {prefix}. Available: {', '.join(EXAMPLES)}")
        return
    for number in selected:
        name, func = EXAMPLES[number]
        print(f"\n{number}  {name}")
        func()


if __name__ == "__main__":
    main()
