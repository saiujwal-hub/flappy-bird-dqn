# Flappy Bird with Deep Q-Learning

A learning project that trains a Deep Q-Network (DQN) to play the
`FlappyBird-v0` Gymnasium environment. Development and training were performed
on Windows using Python 3.13 and an NVIDIA GeForce RTX 5060 Laptop GPU.

The training run completed **40,000 episodes**. This repository includes the
implementation, training configuration, and the saved best model checkpoint.

## Training overview

| Detail | Configuration |
| --- | --- |
| Training run | 40,000 episodes |
| Environment | `FlappyBird-v0` from `flappy-bird-gymnasium` |
| Operating system | Windows |
| Editor | Visual Studio Code |
| Python | 3.13 |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB VRAM |
| Framework | PyTorch 2.11.0 with CUDA 12.8 |
| Observation | 180 normalized LiDAR readings |
| Actions | Do nothing or flap |
| Network | 180 inputs → 256-unit hidden layer with ReLU → 2 Q-values |
| Optimizer | Adam |
| Loss | Mean squared error |

The DQN estimates the future reward for each action. During training, the agent
balances random exploration with choosing the action that has the highest
predicted Q-value.

### Hyperparameters

| Parameter | Value |
| --- | --- |
| Learning rate | `0.001` |
| Discount factor | `0.99` |
| Replay buffer capacity | `100,000` transitions |
| Mini-batch size | `32` |
| Initial epsilon | `1.0` |
| Minimum epsilon | `0.05` |
| Epsilon decay | Multiply by `0.9995` after each episode |
| Optimization frequency | One mini-batch update after each episode once the buffer has more than 32 transitions |
| Target synchronization threshold | More than `10` accumulated game steps, checked after each episode |
| Episode reward cap | `1,000` |

### How training works

1. Reset the game and read the current observation.
2. Choose a random action with probability epsilon; otherwise choose the action
   with the highest predicted Q-value.
3. Store the state, action, next state, reward, and terminal flag in replay memory.
4. At episode end, reduce epsilon and save the current policy if the episode
   sets a new best training reward.
5. Sample a mini-batch and update the policy network using targets calculated
   with the target network, once enough replay transitions are available.
6. Synchronize the target network when the accumulated-step threshold is exceeded.

Epsilon reaches its minimum of `0.05` after approximately **5,990 episodes**.
Testing disables random exploration entirely.

### Saved checkpoint and recorded result

The training log records a best reward of approximately **7.0 at episode 7,871**.
The included `runs/flappybirdv0.pt` stores the best-reward policy, rather than
necessarily the policy from episode 40,000.

Reward includes survival rewards, pipe rewards, and penalties, so a reward of
7.0 does **not** mean seven pipes were passed. A final average-pipes or success-rate
benchmark has not been recorded for this checkpoint.

## Setup on Windows

Clone this repository and open its folder in VS Code. Run commands from the
repository root in a PowerShell terminal.

Create an environment using Python 3.13:

```powershell
py -3.13 -m venv .venv
```

For an NVIDIA RTX 50-series GPU, install the CUDA-enabled PyTorch build used
for this project, followed by the remaining requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify GPU access:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

For CPU execution, install `requirements.txt` with your chosen Python environment.
The agent selects CUDA when available and otherwise falls back to CPU (or MPS
on supported Macs).

## Train

```powershell
.\.venv\Scripts\python.exe -u agent.py flappybirdv0 --train
```

Training runs until interrupted with **Ctrl+C**. It does not open a game window.
Each invocation starts a new network, optimizer, replay buffer, and exploration
schedule. It does not resume from an earlier checkpoint. The network is optimized
once after each episode when enough transitions are available.

The active settings are in `parameters.yaml`: learning rate `0.001`, discount
factor `0.99`, replay capacity `100000`, batch size `32`, and epsilon decaying
from `1.0` to `0.05` by a factor of `0.9995` per episode.

Whenever an episode achieves a new best training reward, the agent overwrites
`runs/flappybirdv0.pt`. Copy the included checkpoint elsewhere before training
if you want to retain it. Training messages are appended to
`runs/flappybirdv0.log`, which is excluded from Git.

## Test the saved model

The saved best checkpoint is included in `runs/flappybirdv0.pt`.

```powershell
.\.venv\Scripts\python.exe -u agent.py flappybirdv0
```

Testing opens the game window and uses greedy actions without updating the model.
Press **Ctrl+C** in the terminal to stop.

The checkpoint comes from the author's local training experiments. Its performance
has not been established with a final benchmark; episode count alone does not
demonstrate reliable pipe passing. The saved best training reward can also differ
from performance during greedy testing.

## Play manually

```powershell
.\.venv\Scripts\python.exe play_manually.py
```

Use **Space** to flap.

## Project files

| File | Purpose |
| --- | --- |
| `agent.py` | Environment interaction, training, and testing |
| `dqn.py` | Fully connected Q-network with one 256-unit hidden layer |
| `experience_replay.py` | Bounded replay buffer and random batch sampling |
| `parameters.yaml` | Active training hyperparameters |
| `play_manually.py` | Keyboard-controlled game |
| `requirements.txt` | Dependency versions from the working environment |
| `runs/flappybirdv0.pt` | Saved best model weights |

The environment uses its default normalized LiDAR observation mode. The network's
input size is obtained from the environment at runtime. Python environments,
editor settings, development backups, and training logs are excluded from Git.
