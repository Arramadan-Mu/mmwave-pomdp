# evaluation/simple_evaluation.py

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
from dataclasses import dataclass
import json
from datetime import datetime

# Add parent directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import custom modules
from models.pomdp_formulation import MmWavePOMDP, POMDPConfig
from stable_baselines3 import PPO
import torch

@dataclass
class EvaluationConfig:
    """Configuration for evaluation"""
    n_episodes: int = 100
    max_steps_per_episode: int = 1000
    save_results: bool = True
    create_plots: bool = True
    plot_style: str = 'seaborn-v0_8'
    
    # Baseline comparison
    compare_baselines: bool = True
    random_baseline: bool = True
    greedy_baseline: bool = True

class BaselineControllers:
    """Implementation of baseline controllers for comparison"""
    
    @staticmethod
    def random_controller(observation: np.ndarray, action_space, num_users: int) -> np.ndarray:
        """Random action selection"""
        return action_space.sample()
    
    @staticmethod
    def greedy_controller(observation: np.ndarray, action_space, num_users: int) -> np.ndarray:
        """Greedy controller: always serve user with highest queue"""
        # Extract queue lengths from observation
        queue_lengths = observation[:num_users]
        
        # Select user with highest queue
        user_select = np.argmax(queue_lengths)
        
        # Use direct transmission (relay = user), best codebook (narrowest beam), no tracking
        relay_select = user_select  # Direct transmission
        codebook_select = action_space.nvec[2] - 1  # Use narrowest beam (highest index)
        track_decision = 0  # No tracking for simplicity
        
        return np.array([user_select, relay_select, codebook_select, track_decision])
    
    @staticmethod
    def round_robin_controller(observation: np.ndarray, action_space, step: int, num_users: int) -> np.ndarray:
        """Round-robin controller: serve users in order"""
        user_select = step % num_users
        relay_select = user_select  # Direct transmission
        codebook_select = 0  # Wide beam for robustness
        track_decision = 1  # Always track
        
        return np.array([user_select, relay_select, codebook_select, track_decision])

class MmWaveEvaluator:
    """Comprehensive evaluation suite for mmWave POMDP controllers"""
    
    def __init__(self, config: Optional[EvaluationConfig] = None):
        self.config = config or EvaluationConfig()
        
        # Setup matplotlib style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Results storage
        self.results = {}
        self.detailed_results = {}
        
        # Create results directory
        self.results_dir = f"results/evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(self.results_dir, exist_ok=True)
        
        print(f"Evaluation results will be saved to: {self.results_dir}")
    
    def evaluate_ppo_model(self, model_path: str, pomdp_config: POMDPConfig) -> Dict[str, Any]:
        """Evaluate trained PPO model"""
        print(f"Evaluating PPO model: {model_path}")
        
        # Load model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = PPO.load(model_path, device=device)
        
        # Create evaluation environment
        env = MmWavePOMDP(pomdp_config)
        
        # Run evaluation episodes
        episode_data = []
        
        for episode in range(self.config.n_episodes):
            obs, _ = env.reset()
            episode_reward = 0
            episode_steps = 0
            
            # Per-episode tracking
            step_rewards = []
            queue_evolution = []
            throughput_evolution = []
            actions_taken = []
            
            done = False
            while not done and episode_steps < self.config.max_steps_per_episode:
                # Get action from model
                action, _ = model.predict(obs, deterministic=True)
                
                # Take step
                obs, reward, done, _, info = env.step(action)
                
                # Record data
                episode_reward += reward
                step_rewards.append(reward)
                queue_evolution.append(info['total_queue_length'])
                throughput_evolution.append(info['throughput_packets_per_slot'])
                actions_taken.append(action.copy())
                
                episode_steps += 1
            
            # Store episode results
            episode_data.append({
                'episode': episode,
                'total_reward': episode_reward,
                'steps': episode_steps,
                'final_delay': info['average_delay'],
                'final_throughput': info['throughput_packets_per_slot'],
                'fairness_index': info['fairness_index'],
                'step_rewards': step_rewards,
                'queue_evolution': queue_evolution,
                'throughput_evolution': throughput_evolution,
                'actions_taken': actions_taken
            })
            
            if (episode + 1) % 10 == 0:
                print(f"PPO evaluation: {episode + 1}/{self.config.n_episodes} episodes completed")
        
        env.close()
        
        # Compute statistics
        rewards = [ep['total_reward'] for ep in episode_data]
        delays = [ep['final_delay'] for ep in episode_data]
        throughputs = [ep['final_throughput'] for ep in episode_data]
        fairness = [ep['fairness_index'] for ep in episode_data]
        
        results = {
            'controller': 'PPO',
            'episodes': self.config.n_episodes,
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_delay': np.mean(delays),
            'std_delay': np.std(delays),
            'mean_throughput': np.mean(throughputs),
            'std_throughput': np.std(throughputs),
            'mean_fairness': np.mean(fairness),
            'std_fairness': np.std(fairness),
            'detailed_data': episode_data
        }
        
        self.results['PPO'] = results
        return results
    
    def evaluate_baseline(self, baseline_name: str, pomdp_config: POMDPConfig) -> Dict[str, Any]:
        """Evaluate baseline controller"""
        print(f"Evaluating {baseline_name} baseline...")
        
        # Create environment
        env = MmWavePOMDP(pomdp_config)
        
        # Select controller
        if baseline_name == 'Random':
            controller = BaselineControllers.random_controller
        elif baseline_name == 'Greedy':
            controller = BaselineControllers.greedy_controller
        elif baseline_name == 'RoundRobin':
            controller = BaselineControllers.round_robin_controller
        else:
            raise ValueError(f"Unknown baseline: {baseline_name}")
        
        # Run evaluation episodes
        episode_data = []
        
        for episode in range(self.config.n_episodes):
            obs, _ = env.reset()
            episode_reward = 0
            episode_steps = 0
            
            done = False
            while not done and episode_steps < self.config.max_steps_per_episode:
                # Get action from baseline controller
                if baseline_name == 'RoundRobin':
                    action = controller(obs, env.action_space, episode_steps, pomdp_config.num_users)
                else:
                    action = controller(obs, env.action_space, pomdp_config.num_users)
                
                # Take step
                obs, reward, done, _, info = env.step(action)
                episode_reward += reward
                episode_steps += 1
            
            # Store episode results
            episode_data.append({
                'episode': episode,
                'total_reward': episode_reward,
                'steps': episode_steps,
                'final_delay': info['average_delay'],
                'final_throughput': info['throughput_packets_per_slot'],
                'fairness_index': info['fairness_index']
            })
            
            if (episode + 1) % 20 == 0:
                print(f"{baseline_name} evaluation: {episode + 1}/{self.config.n_episodes} episodes completed")
        
        env.close()
        
        # Compute statistics
        rewards = [ep['total_reward'] for ep in episode_data]
        delays = [ep['final_delay'] for ep in episode_data]
        throughputs = [ep['final_throughput'] for ep in episode_data]
        fairness = [ep['fairness_index'] for ep in episode_data]
        
        results = {
            'controller': baseline_name,
            'episodes': self.config.n_episodes,
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_delay': np.mean(delays),
            'std_delay': np.std(delays),
            'mean_throughput': np.mean(throughputs),
            'std_throughput': np.std(throughputs),
            'mean_fairness': np.mean(fairness),
            'std_fairness': np.std(fairness),
            'detailed_data': episode_data
        }
        
        self.results[baseline_name] = results
        return results
    
    def run_full_evaluation(self, model_path: str, pomdp_config: POMDPConfig) -> Dict[str, Any]:
        """Run complete evaluation including baselines"""
        print("=== Starting Full Evaluation ===")
        
        # Evaluate PPO model
        ppo_results = self.evaluate_ppo_model(model_path, pomdp_config)
        
        # Evaluate baselines if requested
        if self.config.compare_baselines:
            if self.config.random_baseline:
                self.evaluate_baseline('Random', pomdp_config)
            
            if self.config.greedy_baseline:
                self.evaluate_baseline('Greedy', pomdp_config)
            
            # Always include round-robin for fairness comparison
            self.evaluate_baseline('RoundRobin', pomdp_config)
        
        # Create comparison summary
        self.create_summary()
        
        # Generate plots
        if self.config.create_plots:
            self.create_plots()
        
        # Save results
        if self.config.save_results:
            self.save_results()
        
        print(f"Evaluation completed! Results saved to: {self.results_dir}")
        return self.results
    
    def create_summary(self):
        """Create evaluation summary"""
        print("\n=== Evaluation Summary ===")
        
        # Create comparison table
        controllers = list(self.results.keys())
        metrics = ['mean_reward', 'mean_delay', 'mean_throughput', 'mean_fairness']
        
        print(f"{'Controller':<12} {'Reward':<10} {'Delay':<8} {'Throughput':<10} {'Fairness':<8}")
        print("-" * 60)
        
        for controller in controllers:
            results = self.results[controller]
            print(f"{controller:<12} "
                  f"{results['mean_reward']:<10.2f} "
                  f"{results['mean_delay']:<8.2f} "
                  f"{results['mean_throughput']:<10.2f} "
                  f"{results['mean_fairness']:<8.3f}")
        
        # Find best performer for each metric
        print(f"\nBest performers:")
        
        best_reward = max(controllers, key=lambda c: self.results[c]['mean_reward'])
        print(f"Highest reward: {best_reward} ({self.results[best_reward]['mean_reward']:.2f})")
        
        best_delay = min(controllers, key=lambda c: self.results[c]['mean_delay'])
        print(f"Lowest delay: {best_delay} ({self.results[best_delay]['mean_delay']:.2f})")
        
        best_throughput = max(controllers, key=lambda c: self.results[c]['mean_throughput'])
        print(f"Highest throughput: {best_throughput} ({self.results[best_throughput]['mean_throughput']:.2f})")
        
        best_fairness = max(controllers, key=lambda c: self.results[c]['mean_fairness'])
        print(f"Best fairness: {best_fairness} ({self.results[best_fairness]['mean_fairness']:.3f})")
    
    def create_plots(self):
        """Create evaluation plots"""
        print("Creating evaluation plots...")
        
        controllers = list(self.results.keys())
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('mmWave POMDP Controller Comparison', fontsize=16)
        
        # Plot 1: Reward comparison
        ax1 = axes[0, 0]
        rewards_data = []
        labels = []
        for controller in controllers:
            episode_data = self.results[controller]['detailed_data']
            rewards = [ep['total_reward'] for ep in episode_data]
            rewards_data.append(rewards)
            labels.append(controller)
        
        ax1.boxplot(rewards_data, labels=labels)
        ax1.set_title('Episode Rewards')
        ax1.set_ylabel('Total Reward')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Delay comparison
        ax2 = axes[0, 1]
        delays_data = []
        for controller in controllers:
            episode_data = self.results[controller]['detailed_data']
            delays = [ep['final_delay'] for ep in episode_data]
            delays_data.append(delays)
        
        ax2.boxplot(delays_data, labels=labels)
        ax2.set_title('Average Packet Delay')
        ax2.set_ylabel('Delay (time slots)')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Throughput comparison
        ax3 = axes[1, 0]
        throughput_data = []
        for controller in controllers:
            episode_data = self.results[controller]['detailed_data']
            throughputs = [ep['final_throughput'] for ep in episode_data]
            throughput_data.append(throughputs)
        
        ax3.boxplot(throughput_data, labels=labels)
        ax3.set_title('System Throughput')
        ax3.set_ylabel('Packets/slot')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Fairness comparison
        ax4 = axes[1, 1]
        fairness_data = []
        for controller in controllers:
            episode_data = self.results[controller]['detailed_data']
            fairness = [ep['fairness_index'] for ep in episode_data]
            fairness_data.append(fairness)
        
        ax4.boxplot(fairness_data, labels=labels)
        ax4.set_title('Fairness Index')
        ax4.set_ylabel("Jain's Fairness Index")
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(self.results_dir, 'controller_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        # Create performance evolution plot for PPO
        if 'PPO' in self.results:
            self.plot_ppo_evolution()
    
    def plot_ppo_evolution(self):
        """Plot PPO performance evolution during episodes"""
        ppo_data = self.results['PPO']['detailed_data']
        
        # Select a representative episode for detailed analysis
        rep_episode = ppo_data[len(ppo_data)//2]  # Middle episode
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('PPO Controller Performance Evolution (Representative Episode)', fontsize=14)
        
        steps = range(len(rep_episode['step_rewards']))
        
        # Plot 1: Reward evolution
        axes[0, 0].plot(steps, rep_episode['step_rewards'])
        axes[0, 0].set_title('Step Rewards')
        axes[0, 0].set_xlabel('Time Step')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Queue length evolution
        axes[0, 1].plot(steps, rep_episode['queue_evolution'])
        axes[0, 1].set_title('Total Queue Length')
        axes[0, 1].set_xlabel('Time Step')
        axes[0, 1].set_ylabel('Total Packets in Queue')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Throughput evolution
        axes[1, 0].plot(steps, rep_episode['throughput_evolution'])
        axes[1, 0].set_title('Cumulative Throughput')
        axes[1, 0].set_xlabel('Time Step')
        axes[1, 0].set_ylabel('Packets/slot')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Action distribution
        actions = np.array(rep_episode['actions_taken'])
        user_selections = actions[:, 0]
        
        unique_users, counts = np.unique(user_selections, return_counts=True)
        axes[1, 1].bar(unique_users, counts)
        axes[1, 1].set_title('User Selection Distribution')
        axes[1, 1].set_xlabel('User ID')
        axes[1, 1].set_ylabel('Times Selected')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        evolution_path = os.path.join(self.results_dir, 'ppo_evolution.png')
        plt.savefig(evolution_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_results(self):
        """Save detailed results to files"""
        print("Saving detailed results...")
        
        # Save summary statistics
        summary_path = os.path.join(self.results_dir, 'summary.json')
        summary = {}
        for controller, results in self.results.items():
            # Remove detailed data for summary
            summary[controller] = {k: v for k, v in results.items() if k != 'detailed_data'}
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        # Save detailed results as CSV for further analysis
        all_episodes = []
        for controller, results in self.results.items():
            for episode_data in results['detailed_data']:
                episode_record = {
                    'controller': controller,
                    'episode': episode_data['episode'],
                    'total_reward': episode_data['total_reward'],
                    'final_delay': episode_data['final_delay'],
                    'final_throughput': episode_data['final_throughput'],
                    'fairness_index': episode_data['fairness_index']
                }
                all_episodes.append(episode_record)
        
        df = pd.DataFrame(all_episodes)
        csv_path = os.path.join(self.results_dir, 'detailed_results.csv')
        df.to_csv(csv_path, index=False)
        
        print(f"Results saved to:")
        print(f"  Summary: {summary_path}")
        print(f"  Detailed: {csv_path}")

def main():
    """Main evaluation function"""
    print("=== mmWave POMDP Evaluation Suite ===")
    
    # Configuration
    pomdp_config = POMDPConfig(
        num_users=5,
        num_codebooks=8,
        episode_length=1000
    )
    
    eval_config = EvaluationConfig(
        n_episodes=50,  # Start with fewer episodes for testing
        compare_baselines=True,
        create_plots=True
    )
    
    # Initialize evaluator
    evaluator = MmWaveEvaluator(eval_config)
    
    # Model path (update this to your trained model)
    model_path = "models/final_model"
    
    if not os.path.exists(model_path + ".zip"):
        print(f"Model not found at {model_path}.zip")
        print("Please train a model first using train_simple_ppo.py")
        print("For now, running baseline comparison only...")
        
        # Run only baselines
        evaluator.evaluate_baseline('Random', pomdp_config)
        evaluator.evaluate_baseline('Greedy', pomdp_config)
        evaluator.evaluate_baseline('RoundRobin', pomdp_config)
        evaluator.create_summary()
        
        if eval_config.create_plots:
            evaluator.create_plots()
        
        if eval_config.save_results:
            evaluator.save_results()
    else:
        # Run full evaluation
        results = evaluator.run_full_evaluation(model_path, pomdp_config)
    
    print("Evaluation completed successfully!")

if __name__ == "__main__":
    main()