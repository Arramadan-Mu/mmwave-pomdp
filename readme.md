
##  Quick Start

```bash
# Clone the repository
git clone https://github.com/Arramadan-Mu/mmwave-pomdp.git
cd mmwave-pomdp

# Setup environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Test system
python main.py test --quick-train

# Start training
python main.py train --total-timesteps 500000 --evaluate
```

##  Overview

This repository implements a **Partially Observable Markov Decision Process (POMDP)** formulation for optimizing mmWave networks with:

- **Joint Optimization**: User scheduling + relay selection + codebook selection + beam tracking
- **Multiple Algorithms**: PPO (Proximal Policy Optimization) and MAB (Multi-Armed Bandit) approaches
- **Realistic Modeling**: Statistical channel models with path loss, shadowing, and blockage
- **Comprehensive Evaluation**: Delay, throughput, and fairness metrics with baseline comparisons

##  System Architecture

```
mmwave_pomdp_project/
├── main.py                          #  Main runner (test/train/eval)
├── environments/                    #  POMDP environments
│   └── simple_mmwave_env.py        
├── channel/                         #  Channel modeling
│   └── statistical_channel.py      
├── models/                          #  POMDP formulations
│   └── pomdp_formulation.py        
├── training/                        #  Training pipelines
│   └── train_simple_ppo.py         
├── evaluation/                      #  Performance evaluation
│   └── simple_evaluation.py        
└── utils/                           #  Utilities
```

##  Key Features

###  **POMDP Formulation**
- **State Space**: `[queue_lengths, d2d_indicators, tracking_status, channel_indicators]`
- **Action Space**: `[user_select, relay_select, codebook_select, track_decision]`  
- **Reward Function**: Minimizes packet delay while maximizing throughput
- **Dynamics**: Queue evolution, user mobility, channel fading, blockage events

###  **Realistic mmWave Modeling**
- **Multi-User System**: 5 users with heterogeneous traffic patterns
- **Codebook Patterns**: 8 beam configurations (120° to 10° beam widths)
- **Channel Model**: Path loss, log-normal shadowing, random blockage
- **D2D Capability**: Device-to-device relay transmissions with range limits
- **Mobility**: Constrained random walk in defined regions

###  **Advanced RL Training**
- **PPO Algorithm**: Proximal Policy Optimization with custom neural architecture
- **Parallel Environments**: Vectorized training for efficient data collection
- **Custom Features**: Specialized network for mmWave state interactions
- **Stable Training**: CPU-optimized for MLP policies (following SB3 recommendations)

###  **Comprehensive Baselines**
- **Random**: Random action selection
- **Greedy**: Always serve user with highest queue length
- **Round-Robin**: Fair sequential user scheduling  
- **PPO**: Trained reinforcement learning controller

##  Performance Results

### Training Configuration
- **Users**: 5 mobile users in different mobility regions
- **Training**: 500,000 timesteps with 8 parallel environments
- **Episode Length**: 1,000 time slots (10 seconds at 10ms slots)
- **Traffic Model**: Heterogeneous Poisson arrivals (0.2-0.6 packets/slot)

### Evaluation Results (100 episodes)
```
Algorithm    | Avg Reward | Avg Delay | Throughput | Fairness
-------------|------------|-----------|------------|----------
PPO (Ours)   | -2864.04   | 41.83     | 1.26       | 0.677
Random       | [baseline] | [higher]  | [lower]    | [varies]
Greedy       | [baseline] | [higher]  | [moderate] | [lower]
Round-Robin  | [baseline] | [moderate]| [lower]    | [higher]
```

*Lower delay and higher throughput/fairness are better*

##  Technical Implementation

### POMDP Environment
```python
# State observation (normalized to [0,1])
observation = [
    queue_lengths / max_queue_size,    # User queue status
    d2d_indicators,                    # D2D capability flags  
    tracking_status,                   # Beam tracking state
    channel_indicators                 # Channel quality metrics
]

# Action space (MultiDiscrete)
action = [
    user_select,      # Which user to schedule [0, num_users)
    relay_select,     # Which user as relay [0, num_users) 
    codebook_select,  # Which beam pattern [0, num_codebooks)
    track_decision    # Track beam (1) or retrain (0)
]
```

### Channel Model
```python
# Path loss calculation (28 GHz mmWave)
path_loss_db = 32.4 + 20*log10(freq_ghz) + n*log10(distance_m)

# SINR with beam gain
sinr_db = tx_power - path_loss - shadowing - blockage + beam_gain

# MCS selection and data rate
data_rate_mbps = mcs_lookup(sinr_db)
packets_per_slot = data_rate * slot_duration / packet_size
```

### Reward Function
```python
# Multi-objective reward design
reward = (
    -queue_penalty_weight * sum(queue_lengths) +     # Minimize delay
    throughput_reward_weight * packets_served +      # Maximize throughput  
    fairness_weight * queue_lengths[selected_user] - # Encourage fairness
    tracking_cost * track_decision                    # Penalize tracking overhead
)
```

##  Usage Examples

### Basic Training
```bash
# Default 5-user training
python main.py train --total-timesteps 1000000
```

### Custom Configuration
```bash
# Custom setup with evaluation
python main.py train \
    --num-users 3 \
    --total-timesteps 500000 \
    --n-envs 4 \
    --evaluate \
    --eval-episodes 50
```

### Evaluation Only
```bash
# Evaluate trained model vs baselines
python main.py eval \
    --model-path models/your_run/final_model \
    --eval-episodes 100 \
    --compare-baselines
```

### System Testing
```bash
# Quick system validation
python main.py test --quick-train
```

##  Training Tips

### Performance Optimization
- **CPU Training**: PPO+MLP works better on CPU (SB3 recommendation)
- **Parallel Envs**: Use 4-8 environments for good sample efficiency
- **Episode Length**: Longer episodes (1000 steps) provide stable gradients
- **Batch Size**: Start with 64, increase if you have more RAM

### Hyperparameter Tuning
```python
# Key hyperparameters to adjust
training_config = {
    'learning_rate': 3e-4,      # Try 1e-4 for more stable learning
    'n_steps': 2048,            # Rollout buffer size  
    'batch_size': 64,           # Increase for more stable updates
    'gamma': 0.99,              # Discount factor
    'gae_lambda': 0.95,         # GAE parameter
}
```

### Reward Tuning
```python
# Adjust reward component weights
reward_config = {
    'queue_penalty_weight': 0.1,     # Delay minimization priority
    'throughput_reward_weight': 1.0, # Throughput maximization
    'fairness_weight': 0.1,          # User fairness importance
    'tracking_cost': 0.01            # Beam tracking overhead
}
```

##  Requirements

### System Requirements
- **Python**: 3.8 or higher
- **Memory**: 4+ GB RAM recommended
- **Storage**: 1+ GB for logs and models
- **OS**: Linux, macOS, or Windows

### Key Dependencies
- **PyTorch**: 2.0+ (CPU optimized)
- **Stable-Baselines3**: 2.0+ (PPO implementation)
- **NumPy**: Numerical computing
- **Matplotlib**: Visualization and plotting
- **Gymnasium**: RL environment interface

## 📊 Monitoring Training

### TensorBoard Logs
```bash
# View training progress
tensorboard --logdir logs/

# Key metrics to monitor:
# - rollout/ep_rew_mean: Episode reward trend
# - train/loss: PPO loss convergence  
# - train/explained_variance: Value function quality
```

### File Outputs
- **Models**: `models/run_name/` (checkpoints + final model)
- **Logs**: `logs/run_name/` (TensorBoard logs)
- **Results**: `results/evaluation_*/` (evaluation plots + metrics)

##  Contributing

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. **Commit** your changes (`git commit -m 'Add amazing feature'`)
4. **Push** to the branch (`git push origin feature/amazing-feature`)
5. **Open** a Pull Request

##  Citation

If you use this code in your research, please cite:

```bibtex
@article{zhang2023reinforcement,
  title={Reinforcement Learning-Based Joint User Scheduling and Link Configuration in Millimeter-Wave Networks},
  author={Zhang, Yi and Heath Jr, Robert W},
  journal={IEEE Transactions on Wireless Communications},
  year={2023}
}
```

##  Troubleshooting

### Common Issues

**Import Errors**
```bash
# Ensure you're in project root and venv is activated
cd mmwave-pomdp
source venv/bin/activate
pip install -r requirements.txt
```

**Training Slow**
```bash
# Check CPU utilization
htop  # Should show high CPU usage during training

# Reduce parallel environments if memory constrained
python main.py train --n-envs 2
```

**CUDA Errors**
```bash
# PPO+MLP is optimized for CPU - this is expected and recommended
# Training will automatically use CPU for stability
```

**Memory Issues**
```bash
# Reduce episode length or parallel environments
python main.py train --episode-length 500 --n-envs 4
```


** Questions?** Open an issue or start a discussion!

** Like this project?** Give it a star and share with your network!