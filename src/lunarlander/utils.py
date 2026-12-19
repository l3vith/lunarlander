import gymnasium as gym
import torch
import random

from jaxtyping import Float, Int, Bool, jaxtyped
from beartype import beartype 

from .replay import ReplayBuffer
from .model import DQN

def prefill_buffer(env: gym.Env, buffer: ReplayBuffer, steps: int, seed: int | None = None) -> None:
    state, _ = env.reset()

    for _ in range(steps):
        action = env.action_space.sample()

        next_state, reward, terminated, truncated, _ = env.step(action)
        buffer.push(
            torch.as_tensor(state, dtype=torch.float32),
            torch.tensor(action, dtype=torch.long),
            torch.tensor(reward, dtype=torch.float32), 
            torch.tensor(next_state, dtype=torch.float32), 
            torch.tensor(terminated, dtype=torch.bool)
        )

        if terminated or truncated:
            state, _ = env.reset()
        else:
            state = next_state

@jaxtyped(typechecker=beartype)
def greedy_epsilon_action(policy_model: DQN, state: Float[torch.Tensor, "state_dim"], eps: float, n_actions: int) -> int:
    u = random.uniform(0, 1)

    if u < eps:
        return random.randint(0, n_actions - 1)
    else:
        with torch.no_grad():
            # augment batch dimension
            state = state.unsqueeze(dim=0)

            output = policy_model(state) # B, n_actions
            return torch.max(output, dim=1).indices.item()


def epsilon_decay(eps_start: float, eps_end: float, curr_step: int, eps_decay_steps: int) -> float:
    return eps_end + (eps_start - eps_end) * max(0, 1 - (curr_step) / (eps_decay_steps))