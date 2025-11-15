"""
agent.py - Enhanced Deep Deterministic Policy Gradient (DDPG) Agent

This module implements DDPG for continuous control of the autonomous car.
DDPG is more suitable than DQN for continuous action spaces.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
from collections import deque
from typing import Tuple

class Actor(nn.Module):
    """Actor network for DDPG - outputs continuous actions"""
    
    def __init__(self, state_size: int, action_size: int, hidden_size: int = 256):
        super(Actor, self).__init__()
        
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, action_size)
        
        self.ln1 = nn.LayerNorm(hidden_size)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.ln3 = nn.LayerNorm(hidden_size)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
        
        # Small initialization for output layer
        nn.init.uniform_(self.fc4.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.fc4.bias, -3e-3, 3e-3)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            state: Input state tensor
            
        Returns:
            Action tensor with values in [-1, 1]
        """
        x = F.relu(self.ln1(self.fc1(state)))
        x = F.relu(self.ln2(self.fc2(x)))
        x = F.relu(self.ln3(self.fc3(x)))
        x = torch.tanh(self.fc4(x))  # Output in [-1, 1]
        return x

class Critic(nn.Module):
    """Critic network for DDPG - outputs Q-value for state-action pair"""
    
    def __init__(self, state_size: int, action_size: int, hidden_size: int = 256):
        super(Critic, self).__init__()
        
        # State pathway
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.ln1 = nn.LayerNorm(hidden_size)
        
        # Combined pathway (state + action)
        self.fc2 = nn.Linear(hidden_size + action_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, 1)
        
        self.ln2 = nn.LayerNorm(hidden_size)
        self.ln3 = nn.LayerNorm(hidden_size)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
        
        nn.init.uniform_(self.fc4.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.fc4.bias, -3e-3, 3e-3)
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            state: Input state tensor
            action: Input action tensor
            
        Returns:
            Q-value for state-action pair
        """
        x = F.relu(self.ln1(self.fc1(state)))
        x = torch.cat([x, action], dim=1)
        x = F.relu(self.ln2(self.fc2(x)))
        x = F.relu(self.ln3(self.fc3(x)))
        x = self.fc4(x)
        return x

class OrnsteinUhlenbeckNoise:
    """Ornstein-Uhlenbeck process for exploration noise"""
    
    def __init__(self, size: int, mu: float = 0.0, theta: float = 0.15, 
                 sigma: float = 0.2):
        """
        Initialize OU noise
        
        Args:
            size: Dimension of noise
            mu: Mean of noise
            theta: Rate of mean reversion
            sigma: Volatility
        """
        self.size = size
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(self.size) * self.mu
        self.reset()
    
    def reset(self):
        """Reset internal state"""
        self.state = np.ones(self.size) * self.mu
    
    def sample(self) -> np.ndarray:
        """Generate noise sample"""
        dx = self.theta * (self.mu - self.state) + \
             self.sigma * np.random.randn(self.size)
        self.state += dx
        return self.state

class ReplayBuffer:
    """Experience replay buffer"""
    
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state: np.ndarray, action: np.ndarray, reward: float,
             next_state: np.ndarray, done: bool):
        """Add experience to buffer"""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample batch from buffer"""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            torch.FloatTensor(np.array(states)),
            torch.FloatTensor(np.array(actions)),
            torch.FloatTensor(rewards).unsqueeze(1),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones).unsqueeze(1)
        )
    
    def __len__(self) -> int:
        return len(self.buffer)

class DDPGAgent:
    """Deep Deterministic Policy Gradient Agent"""
    
    def __init__(
        self,
        state_size: int,
        action_size: int,
        actor_lr: float = 0.0001,
        critic_lr: float = 0.001,
        gamma: float = 0.99,
        tau: float = 0.001,
        buffer_size: int = 1000000,
        batch_size: int = 128,
        noise_theta: float = 0.15,
        noise_sigma: float = 0.2,
        device: str = None
    ):
        """
        Initialize DDPG Agent
        
        Args:
            state_size: Dimension of state space
            action_size: Dimension of action space
            actor_lr: Learning rate for actor
            critic_lr: Learning rate for critic
            gamma: Discount factor
            tau: Soft update parameter
            buffer_size: Replay buffer capacity
            batch_size: Training batch size
            noise_theta: OU noise theta parameter
            noise_sigma: OU noise sigma parameter
            device: Device to use (cuda/cpu)
        """
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        
        # Device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Actor networks
        self.actor = Actor(state_size, action_size).to(self.device)
        self.actor_target = Actor(state_size, action_size).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        
        # Critic networks
        self.critic = Critic(state_size, action_size).to(self.device)
        self.critic_target = Critic(state_size, action_size).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # Noise process
        self.noise = OrnsteinUhlenbeckNoise(action_size, theta=noise_theta, 
                                           sigma=noise_sigma)
        self.noise_scale = 1.0
        self.noise_decay = 0.9995
        self.min_noise_scale = 0.01
        
        # Training stats
        self.training_step = 0
        self.actor_losses = []
        self.critic_losses = []
    
    def select_action(self, state: np.ndarray, add_noise: bool = True) -> np.ndarray:
        """
        Select action using actor network
        
        Args:
            state: Current state
            add_noise: Whether to add exploration noise
            
        Returns:
            Action array
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]
        self.actor.train()
        
        if add_noise:
            noise = self.noise.sample() * self.noise_scale
            action = action + noise
            action = np.clip(action, -1.0, 1.0)
        
        return action
    
    def store_transition(self, state: np.ndarray, action: np.ndarray, 
                        reward: float, next_state: np.ndarray, done: bool):
        """Store transition in replay buffer"""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def train(self) -> Tuple[float, float]:
        """
        Train actor and critic networks
        
        Returns:
            Tuple of (actor_loss, critic_loss)
        """
        if len(self.replay_buffer) < self.batch_size:
            return 0.0, 0.0
        
        # Sample batch
        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(self.batch_size)
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # -------------------- Update Critic -------------------- #
        # Compute target Q value
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            target_q = self.critic_target(next_states, next_actions)
            target_q = rewards + (1 - dones) * self.gamma * target_q
        
        # Compute current Q value
        current_q = self.critic(states, actions)
        
        # Critic loss
        critic_loss = F.mse_loss(current_q, target_q)
        
        # Optimize critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        
        # -------------------- Update Actor -------------------- #
        # Compute actor loss (maximize Q value)
        predicted_actions = self.actor(states)
        actor_loss = -self.critic(states, predicted_actions).mean()
        
        # Optimize actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        
        # -------------------- Soft Update Target Networks -------------------- #
        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic, self.critic_target)
        
        # Decay noise
        self.noise_scale = max(self.min_noise_scale, 
                              self.noise_scale * self.noise_decay)
        
        self.training_step += 1
        self.actor_losses.append(actor_loss.item())
        self.critic_losses.append(critic_loss.item())
        
        return actor_loss.item(), critic_loss.item()
    
    def _soft_update(self, source: nn.Module, target: nn.Module):
        """Soft update target network parameters"""
        for target_param, source_param in zip(target.parameters(), 
                                              source.parameters()):
            target_param.data.copy_(
                self.tau * source_param.data + (1.0 - self.tau) * target_param.data
            )
    
    def reset_noise(self):
        """Reset exploration noise"""
        self.noise.reset()
    
    def save(self, filepath: str):
        """Save model checkpoint"""
        checkpoint = {
            'actor_state_dict': self.actor.state_dict(),
            'actor_target_state_dict': self.actor_target.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'critic_target_state_dict': self.critic_target.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'noise_scale': self.noise_scale,
            'training_step': self.training_step
        }
        torch.save(checkpoint, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.actor_target.load_state_dict(checkpoint['actor_target_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        self.noise_scale = checkpoint['noise_scale']
        self.training_step = checkpoint['training_step']
        print(f"Model loaded from {filepath}")


# Alternative: TD3 (Twin Delayed DDPG) for more stable training
class TD3Agent(DDPGAgent):
    """
    Twin Delayed DDPG - Enhanced version of DDPG with:
    - Twin critic networks to reduce overestimation
    - Delayed policy updates
    - Target policy smoothing
    """
    
    def __init__(self, *args, policy_delay: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Second critic network
        self.critic2 = Critic(self.state_size, self.action_size).to(self.device)
        self.critic2_target = Critic(self.state_size, self.action_size).to(self.device)
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), 
                                           lr=kwargs.get('critic_lr', 0.001))
        
        self.policy_delay = policy_delay
        self.policy_noise = 0.2
        self.noise_clip = 0.5
        
        print("Using TD3 (Twin Delayed DDPG) agent")
    
    def train(self) -> Tuple[float, float]:
        """Train with TD3 algorithm"""
        if len(self.replay_buffer) < self.batch_size:
            return 0.0, 0.0
        
        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(self.batch_size)
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        with torch.no_grad():
            # Target policy smoothing
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_actions = (self.actor_target(next_states) + noise).clamp(-1, 1)
            
            # Twin critics
            target_q1 = self.critic_target(next_states, next_actions)
            target_q2 = self.critic2_target(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)
            target_q = rewards + (1 - dones) * self.gamma * target_q
        
        # Update both critics
        current_q1 = self.critic(states, actions)
        current_q2 = self.critic2(states, actions)
        
        critic1_loss = F.mse_loss(current_q1, target_q)
        critic2_loss = F.mse_loss(current_q2, target_q)
        
        self.critic_optimizer.zero_grad()
        critic1_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic2.parameters(), 1.0)
        self.critic2_optimizer.step()
        
        critic_loss = (critic1_loss + critic2_loss) / 2
        
        # Delayed policy update
        actor_loss = torch.tensor(0.0)
        if self.training_step % self.policy_delay == 0:
            predicted_actions = self.actor(states)
            actor_loss = -self.critic(states, predicted_actions).mean()
            
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()
            
            # Soft update targets
            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic, self.critic_target)
            self._soft_update(self.critic2, self.critic2_target)
        
        self.noise_scale = max(self.min_noise_scale, 
                              self.noise_scale * self.noise_decay)
        
        self.training_step += 1
        
        return actor_loss.item(), critic_loss.item()