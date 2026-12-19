import torch
import torch.nn as nn

from jaxtyping import jaxtyped, Float
from beartype import beartype

class DQN(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int, n_actions: int):
        super().__init__()

        self.state_dim: int = state_dim
        self.n_actions: int = n_actions

        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions)
        )

    @jaxtyped(typechecker=beartype)
    def forward(self, x: Float[torch.Tensor, "*batch state_dim"]) -> Float[torch.Tensor, "*batch n_actions"] :
        x = self.network(x)
        return x