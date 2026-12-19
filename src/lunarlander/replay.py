import torch
import random
from collections import deque
from jaxtyping import Float, Int, Bool, jaxtyped
from beartype import beartype 

class ReplayBuffer:
    def __init__(self, batch_size: int, buffer_size: int = 100_000):
        self.queue: deque = deque([], maxlen=buffer_size)
        self.batch_size: int = batch_size

    def __len__(self) -> int:
        return len(self.queue)

    @jaxtyped(typechecker=beartype)
    def sample(self, n_samples: int) -> tuple[
        Float[torch.Tensor, "batch state_dim"], # states
        Int[torch.Tensor, "batch"],             # actions
        Float[torch.Tensor, "batch"],           # rewards
        Float[torch.Tensor, "batch state_dim"], # next state
        Bool[torch.Tensor, "batch"],              # done?
    ]:
        state, actions, rewards, next_state, done = zip(*random.sample(self.queue, n_samples))

        state = torch.stack(state, dim=0)
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_state = torch.stack(next_state)
        done = torch.tensor(done, dtype=torch.bool)

        return (state, actions, rewards, next_state, done)

    @jaxtyped(typechecker=beartype)
    def push(self, state: Float[torch.Tensor, "state_dim"], action: Int[torch.Tensor, ""], reward: Float[torch.Tensor, ""], next_state: Float[torch.Tensor, "state_dim"], done: Bool[torch.Tensor, ""]) -> None:
        self.queue.append(
            (state, action, reward, next_state, done)
        )
