import argparse
from pathlib import Path

import gymnasium as gym
import torch

from .config import Config
from .model import DQN


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch a trained LunarLander policy.")
    parser.add_argument("--checkpoint", type=Path, default=Path("lunarlander_dqn.pt"))
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}. Training saves it at the end.")

    cfg = Config()
    policy = DQN(cfg.state_dim, cfg.hidden_dim, cfg.n_answers)
    policy.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    policy.eval()

    env = gym.make(cfg.env_name, render_mode="human")
    try:
        with torch.inference_mode():
            for episode in range(1, args.episodes + 1):
                state, _ = env.reset(seed=args.seed if episode == 1 else None)
                total_reward = 0.0
                while True:
                    action = policy(torch.as_tensor(state, dtype=torch.float32)).argmax().item()
                    state, reward, terminated, truncated, _ = env.step(action)
                    total_reward += reward
                    if terminated or truncated:
                        break
                print(f"Episode {episode}/{args.episodes} | Return: {total_reward:.1f}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
