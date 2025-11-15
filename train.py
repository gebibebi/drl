"""
train.py - Enhanced Training Loop for Continuous Control

This module implements training with DDPG/TD3 for smooth driving behavior.
"""

import numpy as np
import csv
import os
from datetime import datetime
from typing import Dict
import pygame

from environment import EnhancedTrafficEnvironment
from agent import DDPGAgent, TD3Agent

class MetricsLogger:
    """Enhanced logger for training metrics"""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_file = os.path.join(log_dir, f"training_metrics_{timestamp}.csv")
        
        with open(self.csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Episode', 'Reward', 'Steps', 'Collisions', 'RedLightViolations',
                'SpeedViolations', 'StopSignViolations', 'SmoothnessScore',
                'Success', 'ActorLoss', 'CriticLoss', 'NoiseScale', 
                'AvgSpeed', 'MaxSpeed'
            ])
        
        print(f"Logging metrics to {self.csv_file}")
    
    def log_episode(self, episode: int, reward: float, steps: int,
                   collisions: int, red_light_violations: int,
                   speed_violations: int, stop_sign_violations: int,
                   smoothness_score: float, success: bool,
                   actor_loss: float, critic_loss: float,
                   noise_scale: float, avg_speed: float, max_speed: float):
        """Log episode metrics"""
        with open(self.csv_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                episode, reward, steps, collisions, red_light_violations,
                speed_violations, stop_sign_violations, smoothness_score,
                int(success), actor_loss, critic_loss, noise_scale,
                avg_speed, max_speed
            ])

class EnhancedTrainer:
    """Enhanced trainer for continuous control"""
    
    def __init__(
        self,
        env: EnhancedTrafficEnvironment,
        agent: DDPGAgent,
        num_episodes: int = 2000,
        max_steps_per_episode: int = 3000,
        render_frequency: int = 20,
        save_frequency: int = 100,
        warmup_episodes: int = 10,
        model_dir: str = "models"
    ):
        """
        Initialize trainer
        
        Args:
            env: Training environment
            agent: DDPG/TD3 agent
            num_episodes: Total training episodes
            max_steps_per_episode: Max steps per episode
            render_frequency: Render every N episodes
            save_frequency: Save model every N episodes
            warmup_episodes: Episodes for random exploration
            model_dir: Directory to save models
        """
        self.env = env
        self.agent = agent
        self.num_episodes = num_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.render_frequency = render_frequency
        self.save_frequency = save_frequency
        self.warmup_episodes = warmup_episodes
        
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        
        self.logger = MetricsLogger()
        
        # Training statistics
        self.best_reward = -float('inf')
        self.success_count = 0
        self.recent_rewards = []
        self.recent_successes = []
        self.speeds_history = []
    
    def train(self):
        """Main training loop"""
        print("=" * 70)
        print("Enhanced Autonomous Driving Training with Continuous Control")
        print("=" * 70)
        print(f"Training for {self.num_episodes} episodes")
        print(f"State size: {self.agent.state_size}, Action size: {self.agent.action_size}")
        print(f"Warmup episodes: {self.warmup_episodes}")
        print(f"Agent type: {type(self.agent).__name__}")
        print("-" * 70)
        
        for episode in range(1, self.num_episodes + 1):
            state = self.env.reset()
            self.agent.reset_noise()
            
            episode_reward = 0
            actor_losses = []
            critic_losses = []
            speeds = []
            success = False
            
            should_render = (self.render_frequency > 0 and 
                           episode % self.render_frequency == 0)
            
            # Warmup phase with random actions
            is_warmup = episode <= self.warmup_episodes
            
            for step in range(self.max_steps_per_episode):
                if should_render and self.env.render_mode:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            print("\nTraining interrupted by user")
                            self.save_final_model()
                            return
                
                # Select action
                if is_warmup:
                    # Random exploration during warmup
                    action = np.random.uniform(-1, 1, size=self.agent.action_size)
                else:
                    action = self.agent.select_action(state, add_noise=True)
                
                # Execute action
                next_state, reward, done, info = self.env.step(action)
                
                # Store transition
                self.agent.store_transition(state, action, reward, next_state, done)
                
                # Train agent (skip during warmup)
                if not is_warmup:
                    actor_loss, critic_loss = self.agent.train()
                    if actor_loss > 0:
                        actor_losses.append(actor_loss)
                    if critic_loss > 0:
                        critic_losses.append(critic_loss)
                
                episode_reward += reward
                speeds.append(self.env.agent.velocity)
                state = next_state
                
                if should_render:
                    self.env.render(episode)
                
                if done:
                    if 'success' in info:
                        success = True
                        self.success_count += 1
                    break
            
            # Calculate metrics
            avg_actor_loss = np.mean(actor_losses) if actor_losses else 0.0
            avg_critic_loss = np.mean(critic_losses) if critic_losses else 0.0
            avg_speed = np.mean(speeds) if speeds else 0.0
            max_speed = np.max(speeds) if speeds else 0.0
            
            # Log metrics
            self.logger.log_episode(
                episode=episode,
                reward=episode_reward,
                steps=self.env.steps,
                collisions=self.env.collision_count,
                red_light_violations=self.env.red_light_violations,
                speed_violations=self.env.speed_violations,
                stop_sign_violations=self.env.stop_sign_violations,
                smoothness_score=self.env.smoothness_score,
                success=success,
                actor_loss=avg_actor_loss,
                critic_loss=avg_critic_loss,
                noise_scale=self.agent.noise_scale,
                avg_speed=avg_speed,
                max_speed=max_speed
            )
            
            # Update statistics
            self.recent_rewards.append(episode_reward)
            self.recent_successes.append(int(success))
            if len(self.recent_rewards) > 100:
                self.recent_rewards.pop(0)
                self.recent_successes.pop(0)
            
            # Print progress
            if episode % 10 == 0 or is_warmup:
                avg_reward = np.mean(self.recent_rewards)
                success_rate = np.mean(self.recent_successes) * 100 if self.recent_successes else 0
                
                status = "[WARMUP]" if is_warmup else ""
                print(f"{status} Episode {episode}/{self.num_episodes} | "
                      f"Reward: {episode_reward:.1f} | "
                      f"Avg(100): {avg_reward:.1f} | "
                      f"Success: {success_rate:.1f}% | "
                      f"Noise: {self.agent.noise_scale:.3f} | "
                      f"AvgSpeed: {avg_speed:.2f} | "
                      f"Violations: C:{self.env.collision_count} "
                      f"RL:{self.env.red_light_violations} "
                      f"S:{self.env.speed_violations}")
            
            # Save best model
            if not is_warmup and episode_reward > self.best_reward:
                self.best_reward = episode_reward
                self.save_model("best_model.pth")
                print(f"  ⭐ New best reward: {self.best_reward:.1f} - Model saved!")
            
            # Periodic saving
            if episode % self.save_frequency == 0:
                self.save_model(f"checkpoint_episode_{episode}.pth")
            
            # Curriculum learning: increase difficulty
            if episode % 500 == 0 and episode > 0:
                if self.env.difficulty < 3:
                    self.env.difficulty += 1
                    print(f"\n🎓 Difficulty increased to {self.env.difficulty}\n")
        
        print("\n" + "=" * 70)
        print("Training Completed!")
        print("=" * 70)
        print(f"Best reward: {self.best_reward:.1f}")
        print(f"Total successes: {self.success_count}")
        print(f"Final success rate: {(self.success_count / self.num_episodes) * 100:.2f}%")
        print("=" * 70)
        
        self.save_final_model()
    
    def save_model(self, filename: str):
        """Save model checkpoint"""
        filepath = os.path.join(self.model_dir, filename)
        self.agent.save(filepath)
    
    def save_final_model(self):
        """Save final model with timestamp"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_model(f"final_model_{timestamp}.pth")

def main():
    """Main training function"""
    # Configuration
    NUM_EPISODES = 2000
    DIFFICULTY = 1
    RENDER_FREQUENCY = 20
    USE_TD3 = True  # Set to False to use DDPG
    
    print("Initializing environment...")
    env = EnhancedTrafficEnvironment(
        render_mode=(RENDER_FREQUENCY > 0),
        difficulty=DIFFICULTY
    )
    
    # Get dimensions
    state = env.reset()
    state_size = len(state)
    action_size = 2  # [acceleration, steering]
    
    print(f"State size: {state_size}")
    print(f"Action size: {action_size}")
    
    # Create agent
    print("Creating agent...")
    if USE_TD3:
        agent = TD3Agent(
            state_size=state_size,
            action_size=action_size,
            actor_lr=0.0001,
            critic_lr=0.001,
            gamma=0.99,
            tau=0.005,
            buffer_size=1000000,
            batch_size=128,
            noise_theta=0.15,
            noise_sigma=0.2,
            policy_delay=2
        )
    else:
        agent = DDPGAgent(
            state_size=state_size,
            action_size=action_size,
            actor_lr=0.0001,
            critic_lr=0.001,
            gamma=0.99,
            tau=0.005,
            buffer_size=1000000,
            batch_size=128,
            noise_theta=0.15,
            noise_sigma=0.2
        )
    
    # Create trainer
    trainer = EnhancedTrainer(
        env=env,
        agent=agent,
        num_episodes=NUM_EPISODES,
        render_frequency=RENDER_FREQUENCY,
        save_frequency=100,
        warmup_episodes=10
    )
    
    # Start training
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        trainer.save_final_model()
    finally:
        env.close()

if __name__ == "__main__":
    main()