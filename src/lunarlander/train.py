import torch
import torch.nn as nn
import lightning as L
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import copy
from torch.utils.tensorboard import SummaryWriter

from jaxtyping import jaxtyped, Float
from beartype import beartype

from .model import DQN
from .config import Config
from .replay import ReplayBuffer
from .utils import *

cfg: Config = Config()

def train_loop(env: gym.Env, buffer: ReplayBuffer, policy_model: DQN, target_model: DQN, loss_fn: nn.SmoothL1Loss, optimizer, episodes: int = 1_000, *, writer: SummaryWriter | None = None):
    # initial env setup
    steps = 0
    epsilon = cfg.eps_start
    
    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        ep_reward = 0.0
        
        while not done:
            # decide on action
            action = greedy_epsilon_action(
                policy_model, 
                torch.as_tensor(state, dtype=torch.float32), 
                epsilon,
                cfg.n_answers
            )
            
            # perform that action
            next_state, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            
            # push to buffer
            buffer.push(
                torch.as_tensor(state, dtype=torch.float32),
                torch.tensor(action, dtype=torch.long),
                torch.tensor(reward, dtype=torch.float32), 
                torch.tensor(next_state, dtype=torch.float32), 
                torch.tensor(terminated, dtype=torch.bool)
            )
            
            # sample a batch from buffer
            state_t, action_t, reward_t, next_state_t, done_t = buffer.sample(cfg.batch_size)
            
            
            q = policy_model(state_t) # (B, state_dim) -> (B, n_actions)
            q = torch.gather(q, 1, action_t.unsqueeze(dim=1)) # (B, n_actions) -> (B, 1)
            
            
            with torch.no_grad():
                
                # Traditional DQN
                # q_target = target_model(next_state_t)
                # q_target = torch.max(q_target, dim=1, keepdim=True).values # (B, 1)
            
                # y = reward_t.unsqueeze(dim=1) + cfg.gamma * (~done_t.unsqueeze(dim=1)).float() * q_target
                
                # D-DQN
                next_action = policy_model(next_state_t)
                next_action = torch.argmax(next_action, dim=1, keepdim=True) # (B, 1)
                
                next_value = target_model(next_state_t)
                next_value = torch.gather(next_value, 1, next_action) # (B, 1)
                
                y = reward_t.unsqueeze(dim=1) + cfg.gamma * (~done_t.unsqueeze(dim=1)).float() * next_value
                
            loss = loss_fn(q, y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            with torch.no_grad():
                # polyak averaging
                for target_model_p, policy_model_p in zip(target_model.parameters(), policy_model.parameters()):
                    _ = target_model_p.lerp_(policy_model_p, cfg.tau)

            state = next_state    
            ep_reward += float(reward)
            done = terminated or truncated
            epsilon = epsilon_decay(cfg.eps_start, cfg.eps_end, steps, cfg.eps_decay_steps)
            if writer is not None:
                writer.add_scalar("train/loss", loss.item(), steps)
                writer.add_scalar("train/epsilon", epsilon, steps)
            
        if writer is not None:
            writer.add_scalar("train/episode_reward", ep_reward, ep + 1)
        print(f"Episode: {ep + 1:4d}/{episodes} | Progress: {(ep + 1) / episodes:6.1%} | Reward: {ep_reward:6.1f} | Loss: {loss.item():.4f} | Epsilon: {epsilon:.4f} | Steps: {steps:7d}")

if __name__ == "__main__":    
    _ = L.seed_everything(cfg.seed)

    # create both models
    policy_model: DQN = DQN(cfg.state_dim, cfg.hidden_dim, cfg.n_answers)
    target_model: DQN = copy.deepcopy(policy_model)

    # create training environment 
    env: gym.Env = gym.make(id=cfg.env_name) # set render_mode="human" for visuals

    # create replay buffer & populate it 
    buffer = ReplayBuffer(cfg.batch_size, cfg.buffer_size)

    prefill_buffer(env, buffer, cfg.min_buffer_size, cfg.seed)
    print("[INFO]: Replay Buffer Prefill Complete\n")

    # optimizer and lr setup
    optimizer = torch.optim.Adam(policy_model.parameters(), cfg.lr)
    loss_fn = torch.nn.SmoothL1Loss()

    # Run Training Loop
    with SummaryWriter() as writer:
        train_loop(env, buffer, policy_model, target_model, loss_fn, optimizer, episodes=1_000 ,writer=writer)
    
    # save model
    torch.save(policy_model.state_dict(), "lunarlander_dqn.pt")







