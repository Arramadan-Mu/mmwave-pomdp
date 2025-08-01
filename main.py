# main.py
# Main project runner for mmWave POMDP implementation

import argparse
import sys
import os
import torch
import numpy as np
from datetime import datetime

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

def check_gpu_setup():
    """Check GPU setup and display information"""
    print("=== GPU Setup Check ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
        
        # Test GPU functionality
        try:
            test_tensor = torch.randn(1000, 1000, device='cuda')
            _ = torch.matmul(test_tensor, test_tensor)
            print("✅ GPU functionality test passed")
        except Exception as e:
            print(f"❌ GPU test failed: {e}")
    else:
        print("⚠️  No GPU available - will use CPU (slower training)")
    
    print("-" * 50)

def run_environment_test():
    """Test the basic environment functionality"""
    print("=== Testing Environment ===")
    
    try:
        from models.pomdp_formulation import MmWavePOMDP, POMDPConfig
        
        # Create environment
        config = POMDPConfig(num_users=5, episode_length=100)
        env = MmWavePOMDP(config)
        
        print("✅ Environment created successfully")
        
        # Test reset
        obs, info = env.reset()
        print(f"✅ Environment reset - observation shape: {obs.shape}")
        
        # Test a few steps
        for step in range(5):
            action = env.action_space.sample()
            obs, reward, done, _, info = env.step(action)
            print(f"Step {step+1}: reward={reward:.2f}, queue_sum={info['total_queue_length']:.1f}")
        
        env.close()
        print("✅ Environment test completed successfully")
        
    except Exception as e:
        print(f"❌ Environment test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

def run_channel_test():
    """Test the channel model functionality"""
    print("\n=== Testing Channel Model ===")
    
    try:
        from channel.statistical_channel import StatisticalChannelModel, ChannelParams
        import numpy as np
        
        # Create channel model
        params = ChannelParams()
        channel = StatisticalChannelModel(params)
        
        print("✅ Channel model created successfully")
        
        # Test capacity computation
        tx_pos = np.array([0, 0, 10])
        rx_pos = np.array([100, 100, 1.5])
        
        capacity_info = channel.compute_capacity(tx_pos, rx_pos, 0, 45.0, "test_link")
        
        print(f"✅ Channel capacity test:")
        print(f"   SINR: {capacity_info['sinr_db']:.1f} dB")
        print(f"   Data rate: {capacity_info['data_rate_mbps']:.1f} Mbps")
        print(f"   Packets/slot: {capacity_info['packets_per_slot']:.2f}")
        
        # Test beam optimization
        optimal_angle, max_sinr = channel.optimize_beam_direction(tx_pos, rx_pos, 0, "test_link")
        print(f"✅ Beam optimization test:")
        print(f"   Optimal angle: {optimal_angle:.1f}°")
        print(f"   Max SINR: {max_sinr:.1f} dB")
        
    except Exception as e:
        print(f"❌ Channel model test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

def run_quick_training():
    """Run a quick training session for testing"""
    print("\n=== Quick Training Test ===")
    
    try:
        from training.train_simple_ppo import MmWaveTrainer
        from models.pomdp_formulation import POMDPConfig
        
        # Quick training configuration
        pomdp_config = POMDPConfig(
            num_users=3,  # Fewer users for faster testing
            episode_length=200,  # Shorter episodes
            use_gpu=torch.cuda.is_available()
        )
        
        # Use default training config but override specific values for quick test
        trainer = MmWaveTrainer(pomdp_config)
        default_config = trainer._get_default_training_config()
        
        # Update for quick training
        training_config = default_config.copy()
        training_config.update({
            'total_timesteps': 10_000,  # Very short training
            'n_envs': 2,  # Fewer parallel environments
            'eval_freq': 5_000,
            'save_freq': 10_000
        })
        
        # Re-initialize trainer with updated config
        trainer = MmWaveTrainer(pomdp_config, training_config)
        
        print("✅ Trainer initialized")
        
        # Run quick training
        model = trainer.train()
        
        print("✅ Quick training completed")
        
        # Quick evaluation
        results = trainer.evaluate(n_episodes=5)
        
        print("✅ Quick evaluation completed")
        print(f"   Average reward: {np.mean(results['rewards']):.2f}")
        print(f"   Average delay: {np.mean(results['delays']):.2f}")
        
        trainer.close()
        
    except Exception as e:
        print(f"❌ Quick training test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

def run_full_training(args):
    """Run full training session"""
    print("=== Starting Full Training ===")
    
    from training.train_simple_ppo import MmWaveTrainer
    from models.pomdp_formulation import POMDPConfig
    
    # Configuration
    pomdp_config = POMDPConfig(
        num_users=args.num_users,
        num_codebooks=args.num_codebooks,
        episode_length=args.episode_length,
        use_gpu=torch.cuda.is_available()
    )
    
    # Get default training config and update with user parameters
    trainer = MmWaveTrainer(pomdp_config)
    default_config = trainer._get_default_training_config()
    
    training_config = default_config.copy()
    training_config.update({
        'total_timesteps': args.total_timesteps,
        'n_envs': args.n_envs,
        'eval_freq': args.eval_freq,
        'save_freq': args.save_freq
    })
    
    # For stability, use CPU for PPO training (GPU provides minimal benefit for MLP policies)
    print("Note: Using CPU for PPO training (recommended by Stable-Baselines3 for MLP policies)")
    print("This provides better stability and comparable speed for non-CNN policies.\n")
    
    # Re-initialize trainer with complete config
    trainer = MmWaveTrainer(pomdp_config, training_config)
    model = trainer.train()
    
    # Run evaluation
    if args.evaluate:
        print("\nRunning post-training evaluation...")
        results = trainer.evaluate(n_episodes=args.eval_episodes)
        
        print(f"\nFinal Results:")
        print(f"Average reward: {np.mean(results['rewards']):.2f}")
        print(f"Average delay: {np.mean(results['delays']):.2f}")
        print(f"Average throughput: {np.mean(results['throughputs']):.2f}")
    
    trainer.close()

def run_evaluation(args):
    """Run evaluation of trained model"""
    print("=== Running Evaluation ===")
    
    from evaluation.simple_evaluation import MmWaveEvaluator, EvaluationConfig
    from models.pomdp_formulation import POMDPConfig
    
    # Check if model exists
    if not os.path.exists(args.model_path + ".zip"):
        print(f"❌ Model not found: {args.model_path}.zip")
        print("Please train a model first or specify correct path")
        return
    
    # Configuration
    pomdp_config = POMDPConfig(
        num_users=args.num_users,
        num_codebooks=args.num_codebooks,
        episode_length=args.episode_length
    )
    
    eval_config = EvaluationConfig(
        n_episodes=args.eval_episodes,
        compare_baselines=args.compare_baselines,
        create_plots=args.create_plots
    )
    
    # Run evaluation
    evaluator = MmWaveEvaluator(eval_config)
    results = evaluator.run_full_evaluation(args.model_path, pomdp_config)
    
    print("✅ Evaluation completed successfully!")

def main():
    parser = argparse.ArgumentParser(description="mmWave POMDP Project Runner")
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Run system tests')
    test_parser.add_argument('--quick-train', action='store_true', 
                           help='Include quick training test')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train PPO model')
    train_parser.add_argument('--num-users', type=int, default=5)
    train_parser.add_argument('--num-codebooks', type=int, default=8)
    train_parser.add_argument('--episode-length', type=int, default=1000)
    train_parser.add_argument('--total-timesteps', type=int, default=1_000_000)
    train_parser.add_argument('--n-envs', type=int, default=8)
    train_parser.add_argument('--eval-freq', type=int, default=10_000)
    train_parser.add_argument('--save-freq', type=int, default=50_000)
    train_parser.add_argument('--evaluate', action='store_true',
                           help='Run evaluation after training')
    train_parser.add_argument('--eval-episodes', type=int, default=100)
    
    # Evaluate command
    eval_parser = subparsers.add_parser('eval', help='Evaluate trained model')
    eval_parser.add_argument('--model-path', type=str, required=True,
                           help='Path to trained model (without .zip)')
    eval_parser.add_argument('--num-users', type=int, default=5)
    eval_parser.add_argument('--num-codebooks', type=int, default=8)
    eval_parser.add_argument('--episode-length', type=int, default=1000)
    eval_parser.add_argument('--eval-episodes', type=int, default=100)
    eval_parser.add_argument('--compare-baselines', action='store_true', default=True)
    eval_parser.add_argument('--create-plots', action='store_true', default=True)
    
    # Parse arguments
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # Always check GPU setup first
    check_gpu_setup()
    
    if args.command == 'test':
        print("Running system tests...")
        
        # Basic tests
        env_ok = run_environment_test()
        channel_ok = run_channel_test()
        
        if env_ok and channel_ok:
            print("✅ Basic tests passed!")
            
            if args.quick_train:
                train_ok = run_quick_training()
                if train_ok:
                    print("✅ All tests passed! System is ready.")
                else:
                    print("❌ Training test failed")
            else:
                print("✅ Basic tests passed! Run with --quick-train to test training.")
        else:
            print("❌ Basic tests failed - please check your setup")
    
    elif args.command == 'train':
        run_full_training(args)
    
    elif args.command == 'eval':
        run_evaluation(args)

if __name__ == "__main__":
    main()