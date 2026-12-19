from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    # ENVIRONMENT
    env_name: str = "LunarLander-v3"
    seed: int = 88

    # REPLAY BUFFER
    buffer_size: int = 100_000
    batch_size: int = 128
    min_buffer_size: int = 1_000

    # HYPERPARAMETERS
    lr: float = 3e-4
    gamma: float = 0.99
    grad_clip: float = 10.0

    # GREEDY EPSILON
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 30_000

    # DQN
    tau: float = 0.005

    # MODEL PARAMETERS
    hidden_dim: int = 128
    state_dim: int = 8
    n_answers: int = 4