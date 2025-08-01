# training/train_simple_ppo.py

import os
import sys
import torch
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Callable

# Add parent directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Stable-Baselines3 imports
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, CallbackList, BaseCallback
)
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.logger import configure

# Custom imports
from models.pomdp_formulation import MmWavePOMDP, POMDPConfig
import torch.nn as nn

class CustomMmWavePolicy(BaseFeaturesExtractor):
    """
    Custom feature extractor for mmWave POMDP
    Designed to capture interactions between queue states and channel conditions
    """
    
    def __init__(self, observation_space, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        
        # Input dimension: 4 * num_users (queue, d2d, tracking, channel)
        input_dim = observation_space.shape[0]
        num_users = input_dim // 4
        
        # Separate processing for different state components
        self.queue_net = nn.Sequential(
            nn.Linear(num_users, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        self.d2d_net = nn.Sequential(
            nn.Linear(num_users, 32),
            nn.ReLU(),
            nn.Linear(32, 16)
        )
        
        self.tracking_net = nn.Sequential(
            nn.Linear(num_users, 32),
            nn.ReLU(), 
            nn.Linear(32, 16)
        )
        
        self.channel_net = nn.Sequential(
            nn.Linear(num_users, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        # Combined processing
        combined_dim = 32 + 16 + 16 + 32  # Sum of above outputs
        self.combined_net = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, features_dim)
        )
        
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        batch_size = observations.shape[0]
        num_users = observations.shape[1] // 4
        
        # Split observation into components
        queue_features = observations[:, :num_users]
        d2d_features = observations[:, num_users:2*num_users]
        tracking_features = observations[:, 2*num_users:3*num_users]
        channel_features = observations[:, 3*num_users:]
        
        # Process each component
        queue_out = self.queue_net(queue_features)
        d2d_out = self.d2d_net(d2d_features)
        tracking_out = self.tracking_net(tracking_features)
        channel_out = self.channel_net(channel_features)
        
        # Combine features
        combined = torch.cat([queue_out, d2d_out, tracking_out, channel_out], dim=1)
        features = self.combined_net(combined)
        
        return features

class TrainingCallback(BaseCallback):
    """Custom callback for training monitoring"""
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.queue_delays = []
        self.throughputs = []
        
    def _on_step(self) -> bool:
        # Log training metrics every 1000 steps
        if self.num_timesteps % 1000 == 0:
            if len(self.episode_rewards) > 0:
                mean_reward = np.mean(self.episode_rewards[-100:])
                mean_delay = np.mean(self.queue_delays[-100:]) if self.queue_delays else 0
                mean_throughput = np.mean(self.throughputs[-100:]) if self.throughputs else 0
                
                self.logger.record("train/mean_reward_100ep", mean_reward)
                self.logger.record("train/mean_delay_100ep", mean_delay)
                self.logger.record("train/mean_throughput_100ep", mean_throughput)
        
        return True
    
    def _on_rollout_end(self) -> None:
        # Collect episode statistics
        if hasattr(self.locals, 'infos') and self.locals['infos'] is not None:
            for info in self.locals['infos']:
                if isinstance(info, dict):
                    if 'average_delay' in info:
                        self.queue_delays.append(info['average_delay'])
                    if 'throughput_packets_per_slot' in info:
                        self.throughputs.append(info['throughput_packets_per_slot'])

class MmWaveTrainer:
    """Main trainer class for mmWave POMDP using PPO"""
    
    def __init__(self, config: Optional[POMDPConfig] = None, 
                 training_config: Optional[Dict] = None):
        
        self.config = config or POMDPConfig()
        self.training_config = training_config or self._get_default_training_config()
        
        # Setup device (Use CPU for PPO+MLP for stability, as recommended by SB3)
        self.device = "cpu"  # PPO with MLP works better on CPU
        print(f"Using device: {self.device} (recommended for PPO+MLP)")
        if torch.cuda.is_available():
            print(f"GPU available but using CPU for stable PPO training")
            print(f"GPU: {torch.cuda.get_device_name()}")
            print(f"Note: GPU provides minimal benefit for MLP policies in PPO")
        
        # Create directories
        self._setup_directories()
        
        # Initialize environment and model
        self.env = None
        self.model = None
        
    def _get_default_training_config(self) -> Dict:
        """Get default training configuration optimized for GPU"""
        return {
            # PPO hyperparameters
            'learning_rate': 3e-4,
            'n_steps': 2048,
            'batch_size': 64,
            'n_epochs': 10,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_range': 0.2,
            'clip_range_vf': None,
            'ent_coef': 0.01,
            'vf_coef': 0.5,
            'max_grad_norm': 0.5,
            
            # Training parameters
            'total_timesteps': 1_000_000,
            'n_envs': 8,  # Parallel environments
            'eval_freq': 10_000,
            'save_freq': 50_000,
            
            # Policy network
            'policy_kwargs': {
                'features_extractor_class': CustomMmWavePolicy,
                'features_extractor_kwargs': {'features_dim': 256},
                'net_arch': [dict(pi=[128, 64], vf=[128, 64])],
                'activation_fn': torch.nn.ReLU
            }
        }
    
    def _setup_directories(self):
        """Setup training directories"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_name = f"mmwave_ppo_{timestamp}"
        
        self.log_dir = f"logs/{self.run_name}"
        self.model_dir = f"models/{self.run_name}"
        self.eval_dir = f"eval/{self.run_name}"
        
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.eval_dir, exist_ok=True)
        
        print(f"Training run: {self.run_name}")
        print(f"Logs: {self.log_dir}")
        print(f"Models: {self.model_dir}")
    
    def create_env(self) -> MmWavePOMDP:
        """Create single environment instance"""
        return MmWavePOMDP(self.config)
    
    def setup_training(self):
        """Setup training environment and model"""
        print("Setting up training environment...")
        
        # Create vectorized environment for parallel training
        if self.training_config['n_envs'] > 1:
            self.env = make_vec_env(
                self.create_env,
                n_envs=self.training_config['n_envs'],
                vec_env_cls=SubprocVecEnv if self.training_config['n_envs'] > 4 else DummyVecEnv
            )
        else:
            self.env = DummyVecEnv([self.create_env])
        
        print(f"Created {self.training_config['n_envs']} parallel environments")
        
        # Initialize PPO model
        print("Initializing PPO model...")
        self.model = PPO(
            "MlpPolicy",
            self.env,
            learning_rate=self.training_config['learning_rate'],
            n_steps=self.training_config['n_steps'],
            batch_size=self.training_config['batch_size'],
            n_epochs=self.training_config['n_epochs'],
            gamma=self.training_config['gamma'],
            gae_lambda=self.training_config['gae_lambda'],
            clip_range=self.training_config['clip_range'],
            clip_range_vf=self.training_config['clip_range_vf'],
            ent_coef=self.training_config['ent_coef'],
            vf_coef=self.training_config['vf_coef'],
            max_grad_norm=self.training_config['max_grad_norm'],
            policy_kwargs=self.training_config['policy_kwargs'],
            device=self.device,
            verbose=1
        )
        
        # Setup logger
        self.model.set_logger(configure(self.log_dir, ["stdout", "csv", "tensorboard"]))
        
        print("PPO model initialized successfully")
        self._print_model_info()
    
    def _print_model_info(self):
        """Print model information"""
        total_params = sum(p.numel() for p in self.model.policy.parameters())
        trainable_params = sum(p.numel() for p in self.model.policy.parameters() if p.requires_grad)
        
        print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
        print(f"Observation space: {self.env.observation_space}")
        print(f"Action space: {self.env.action_space}")
    
    def setup_callbacks(self):
        """Setup training callbacks"""
        callbacks = []
        
        # Evaluation callback
        eval_env = MmWavePOMDP(self.config)
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=self.model_dir,
            log_path=self.eval_dir,
            eval_freq=self.training_config['eval_freq'],
            n_eval_episodes=10,
            deterministic=True,
            render=False
        )
        callbacks.append(eval_callback)
        
        # Checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=self.training_config['save_freq'],
            save_path=self.model_dir,
            name_prefix="checkpoint"
        )
        callbacks.append(checkpoint_callback)
        
        # Custom training callback
        training_callback = TrainingCallback(verbose=1)
        callbacks.append(training_callback)
        
        return CallbackList(callbacks)
    
    def train(self):
        """Main training loop"""
        if self.model is None:
            self.setup_training()
        
        print(f"\nStarting training for {self.training_config['total_timesteps']:,} timesteps...")
        print(f"Using {self.training_config['n_envs']} parallel environments")
        print(f"Device: {self.device} (optimal for PPO+MLP)")
        
        # Setup callbacks
        callbacks = self.setup_callbacks()
        
        # Start training
        start_time = datetime.now()
        
        try:
            self.model.learn(
                total_timesteps=self.training_config['total_timesteps'],
                callback=callbacks,
                progress_bar=True
            )
            
        except KeyboardInterrupt:
            print("\nTraining interrupted by user")
        
        end_time = datetime.now()
        training_duration = end_time - start_time
        
        print(f"\nTraining completed!")
        print(f"Duration: {training_duration}")
        print(f"Final model saved to: {self.model_dir}")
        
        # Save final model
        final_model_path = os.path.join(self.model_dir, "final_model")
        self.model.save(final_model_path)
        print(f"Final model saved: {final_model_path}")
        
        return self.model
    
    def evaluate(self, model_path: Optional[str] = None, n_episodes: int = 100):
        """Evaluate trained model"""
        if model_path:
            print(f"Loading model from: {model_path}")
            model = PPO.load(model_path, device=self.device)
        else:
            model = self.model
            
        if model is None:
            raise ValueError("No model available for evaluation")
        
        # Create evaluation environment
        eval_env = MmWavePOMDP(self.config)
        
        print(f"Evaluating model for {n_episodes} episodes...")
        
        episode_rewards = []
        episode_delays = []
        episode_throughputs = []
        fairness_indices = []
        
        for episode in range(n_episodes):
            obs, _ = eval_env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, _, info = eval_env.step(action)
                episode_reward += reward
            
            episode_rewards.append(episode_reward)
            episode_delays.append(info['average_delay'])
            episode_throughputs.append(info['throughput_packets_per_slot'])
            fairness_indices.append(info['fairness_index'])
            
            if (episode + 1) % 10 == 0:
                print(f"Episode {episode + 1}/{n_episodes} completed")
        
        # Print evaluation results
        print(f"\nEvaluation Results ({n_episodes} episodes):")
        print(f"Average reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
        print(f"Average delay: {np.mean(episode_delays):.2f} ± {np.std(episode_delays):.2f}")
        print(f"Average throughput: {np.mean(episode_throughputs):.2f} ± {np.std(episode_throughputs):.2f}")
        print(f"Average fairness: {np.mean(fairness_indices):.3f} ± {np.std(fairness_indices):.3f}")
        
        return {
            'rewards': episode_rewards,
            'delays': episode_delays,
            'throughputs': episode_throughputs,
            'fairness': fairness_indices
        }
    
    def close(self):
        """Clean up resources"""
        if self.env:
            self.env.close()

def main():
    """Main training function"""
    print("=== mmWave POMDP PPO Training ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # Configuration
    pomdp_config = POMDPConfig(
        num_users=5,
        num_codebooks=8,
        episode_length=1000,
        use_gpu=True
    )
    
    training_config = {
        'total_timesteps': 500_000,  # Start with smaller number for testing
        'n_envs': 4,  # Moderate parallelism
        'eval_freq': 5_000,
        'save_freq': 25_000
    }
    
    # Initialize trainer
    trainer = MmWaveTrainer(pomdp_config, training_config)
    
    try:
        # Train model
        model = trainer.train()
        
        # Evaluate model
        results = trainer.evaluate(n_episodes=50)
        
        print("\nTraining and evaluation completed successfully!")
        
    except Exception as e:
        print(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        trainer.close()

if __name__ == "__main__":
    main()