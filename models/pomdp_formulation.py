# models/pomdp_formulation.py

import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import sys
import os

# Add parent directories to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from channel.statistical_channel import StatisticalChannelModel, ChannelParams

@dataclass
class POMDPConfig:
    """Configuration for POMDP formulation"""
    num_users: int = 5
    num_codebooks: int = 8
    max_queue_size: int = 50
    episode_length: int = 1000
    slot_duration: float = 0.01  # 10ms slots
    
    # Traffic parameters
    traffic_rates: List[float] = None  # Will be set to default if None
    
    # Reward parameters
    queue_penalty_weight: float = 0.1
    throughput_reward_weight: float = 1.0
    fairness_weight: float = 0.1
    tracking_cost: float = 0.01
    
    # Channel parameters
    use_gpu: bool = True
    
    def __post_init__(self):
        if self.traffic_rates is None:
            # Generate traffic rates based on number of users
            # First user gets high traffic, others get moderate
            traffic_rates = [0.2] * self.num_users  # Default moderate traffic
            if self.num_users > 1:
                traffic_rates[1] = 0.6  # Second user gets high traffic
            self.traffic_rates = traffic_rates

class MmWavePOMDP(gym.Env):
    """
    Complete POMDP formulation for mmWave Joint User Scheduling and Link Configuration
    
    State Space: Partially observable system state
    Action Space: Joint decisions on scheduling and link configuration
    Reward: Designed to minimize delay while maximizing throughput
    """
    
    def __init__(self, config: Optional[POMDPConfig] = None):
        super().__init__()
        
        self.config = config or POMDPConfig()
        
        # Initialize channel model (use CPU for consistency)
        channel_params = ChannelParams()
        self.channel_model = StatisticalChannelModel(channel_params, use_gpu=False)
        
        # Environment setup
        self.num_users = self.config.num_users
        self.num_codebooks = self.config.num_codebooks
        self.max_queue_size = self.config.max_queue_size
        
        # Define observation space: [queue_lengths, d2d_indicators, tracking_status, channel_indicators]
        obs_dim = 4 * self.num_users
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        
        # Define action space: [user_select, relay_select, codebook_select, track_decision]
        self.action_space = spaces.MultiDiscrete([
            self.num_users,      # Which user to schedule
            self.num_users,      # Which user as relay (same = direct transmission)
            self.num_codebooks,  # Which codebook to use
            2                    # Track beam (1) or retrain (0)
        ])
        
        # System state variables
        self.reset()
        
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset POMDP to initial state"""
        super().reset(seed=seed)
        
        # Initialize network topology
        self._initialize_topology()
        
        # Initialize user queues
        self.queue_lengths = np.random.randint(0, 5, size=self.num_users).astype(np.float32)
        
        # Initialize D2D capabilities (all users can potentially use D2D)
        self.d2d_indicators = np.ones(self.num_users, dtype=np.float32)
        
        # Initialize beam tracking status
        self.tracking_status = np.zeros(self.num_users, dtype=np.float32)
        
        # Initialize beam directions (random initially)
        self.beam_directions = np.random.uniform(0, 360, self.num_users)
        
        # Initialize channel indicators
        self.channel_indicators = self._compute_channel_indicators()
        
        # Reset performance tracking
        self.episode_step = 0
        self.total_packets_served = 0
        self.total_delay = 0.0
        self.user_service_count = np.zeros(self.num_users)
        
        # Reset channel model memory
        self.channel_model.reset_channel_memory()
        
        return self._get_observation(), self._get_info()
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one POMDP step"""
        user_select, relay_select, codebook_select, track_decision = action
        
        # Validate action
        user_select = int(np.clip(user_select, 0, self.num_users - 1))
        relay_select = int(np.clip(relay_select, 0, self.num_users - 1))
        codebook_select = int(np.clip(codebook_select, 0, self.num_codebooks - 1))
        track_decision = int(np.clip(track_decision, 0, 1))
        
        # Store action for analysis
        current_action = [user_select, relay_select, codebook_select, track_decision]
        
        # Update environment dynamics
        self._update_arrivals()
        self._update_mobility()
        self._update_channel_conditions()
        
        # Process transmission
        transmission_result = self._process_transmission(
            user_select, relay_select, codebook_select, track_decision
        )
        
        # Update system state
        self._update_system_state(transmission_result, current_action)
        
        # Calculate reward
        reward = self._calculate_reward(transmission_result, current_action)
        
        # Update performance metrics
        self._update_metrics(transmission_result)
        
        # Check if episode is done
        self.episode_step += 1
        done = self.episode_step >= self.config.episode_length
        
        return self._get_observation(), reward, done, False, self._get_info()
    
    def _initialize_topology(self):
        """Initialize network topology with AP and user positions"""
        # Access Point at center, elevated
        self.ap_position = np.array([250.0, 250.0, 10.0])
        
        # Initialize user positions in different mobility regions
        self.user_positions = np.zeros((self.num_users, 3))
        
        # Define base mobility regions for users (expandable)
        base_mobility_regions = [
            ([50, 150], [50, 150]),    # User 0: Northwest region
            ([200, 400], [200, 400]),  # User 1: Central-east region (high traffic)
            ([50, 150], [200, 400]),   # User 2: Southwest region
            ([200, 400], [50, 150]),   # User 3: Northeast region
            ([300, 450], [300, 450])   # User 4: Southeast region
        ]
        
        # Generate mobility regions for actual number of users
        mobility_regions = []
        for i in range(self.num_users):
            if i < len(base_mobility_regions):
                # Use predefined regions
                mobility_regions.append(base_mobility_regions[i])
            else:
                # Generate additional regions for extra users
                # Distribute around the area
                angle = (i - len(base_mobility_regions)) * (2 * np.pi / max(1, self.num_users - len(base_mobility_regions)))
                center_x = 250 + 150 * np.cos(angle)
                center_y = 250 + 150 * np.sin(angle)
                
                # Create 100x100 region around this center
                x_range = [max(50, center_x - 50), min(450, center_x + 50)]
                y_range = [max(50, center_y - 50), min(450, center_y + 50)]
                mobility_regions.append((x_range, y_range))
        
        for i, (x_range, y_range) in enumerate(mobility_regions):
            self.user_positions[i, 0] = np.random.uniform(x_range[0], x_range[1])
            self.user_positions[i, 1] = np.random.uniform(y_range[0], y_range[1])
            self.user_positions[i, 2] = 1.5  # User height
    
    def _compute_channel_indicators(self) -> np.ndarray:
        """Compute channel quality indicators for observation"""
        indicators = np.zeros(self.num_users, dtype=np.float32)
        
        for i in range(self.num_users):
            # Use current beam direction and best codebook for estimation
            link_id = f"ap_user_{i}"
            capacity_info = self.channel_model.compute_capacity(
                self.ap_position, self.user_positions[i],
                0, self.beam_directions[i], link_id  # Use codebook 0 for estimation
            )
            
            # Normalize SINR to [0, 1] range for observation
            sinr_db = capacity_info['sinr_db']
            normalized_sinr = np.clip((sinr_db + 10) / 40, 0, 1)  # Map [-10, 30] dB to [0, 1]
            indicators[i] = normalized_sinr
            
        return indicators
    
    def _update_arrivals(self):
        """Update packet arrivals based on traffic model"""
        traffic_rates = np.array(self.config.traffic_rates)
        arrivals = np.random.poisson(traffic_rates)
        
        # Add arrivals to queues
        self.queue_lengths += arrivals
        self.queue_lengths = np.clip(self.queue_lengths, 0, self.max_queue_size)
    
    def _update_mobility(self):
        """Update user positions with constrained random walk"""
        # Random movement with different mobility patterns per user
        mobility_std = [1.0, 2.0, 1.5, 1.0, 0.5]  # Different mobility rates
        
        for i in range(self.num_users):
            # Random movement
            movement = np.random.normal(0, mobility_std[i], 2)
            self.user_positions[i, :2] += movement
            
            # Keep users within area bounds
            self.user_positions[i, 0] = np.clip(self.user_positions[i, 0], 10, 490)
            self.user_positions[i, 1] = np.clip(self.user_positions[i, 1], 10, 490)
    
    def _update_channel_conditions(self):
        """Update channel quality indicators"""
        self.channel_indicators = self._compute_channel_indicators()
    
    def _process_transmission(self, user_select: int, relay_select: int, 
                            codebook_select: int, track_decision: int) -> Dict[str, Any]:
        """Process transmission and return detailed results"""
        result = {
            'packets_served': 0.0,
            'data_rate_mbps': 0.0,
            'sinr_db': -np.inf,
            'transmission_mode': 'none',
            'relay_overhead': 0.0
        }
        
        # Check if selected user has packets to transmit
        if self.queue_lengths[user_select] <= 0:
            return result
        
        # Determine transmission mode and compute capacity
        if user_select == relay_select:
            # Direct transmission
            link_id = f"ap_user_{user_select}"
            capacity_info = self.channel_model.compute_capacity(
                self.ap_position, self.user_positions[user_select],
                codebook_select, self.beam_directions[user_select], link_id
            )
            result['transmission_mode'] = 'direct'
            
        else:
            # Relay transmission (two-hop)
            # Compute AP -> Relay link
            relay_link_id = f"ap_user_{relay_select}"
            relay_capacity = self.channel_model.compute_capacity(
                self.ap_position, self.user_positions[relay_select],
                codebook_select, self.beam_directions[relay_select], relay_link_id
            )
            
            # Compute Relay -> Destination link (assume simple D2D)
            d2d_link_id = f"user_{relay_select}_user_{user_select}"
            d2d_capacity = self._compute_d2d_capacity(relay_select, user_select, d2d_link_id)
            
            # Relay capacity is bottleneck of two links
            if d2d_capacity['packets_per_slot'] > 0:
                min_rate = min(relay_capacity['data_rate_mbps'], d2d_capacity['data_rate_mbps'])
                capacity_info = relay_capacity.copy()
                capacity_info['data_rate_mbps'] = min_rate * 0.5  # Half rate due to two hops
                capacity_info['packets_per_slot'] = min_rate * 0.5 * 1e6 * 0.01 / (1500 * 8)
                result['transmission_mode'] = 'relay'
                result['relay_overhead'] = 0.5  # 50% overhead for two-hop transmission
            else:
                # D2D link failed, fall back to direct transmission
                link_id = f"ap_user_{user_select}"
                capacity_info = self.channel_model.compute_capacity(
                    self.ap_position, self.user_positions[user_select],
                    codebook_select, self.beam_directions[user_select], link_id
                )
                result['transmission_mode'] = 'direct_fallback'
        
        # Apply beam tracking benefit
        if track_decision == 1 and self.tracking_status[user_select] > 0:
            capacity_info['packets_per_slot'] *= 1.1  # 10% improvement
        
        # Compute packets served
        packets_available = self.queue_lengths[user_select]
        packets_can_serve = capacity_info['packets_per_slot']
        packets_served = min(packets_available, packets_can_serve)
        
        # Update result
        result.update({
            'packets_served': packets_served,
            'data_rate_mbps': capacity_info['data_rate_mbps'],
            'sinr_db': capacity_info['sinr_db'],
        })
        
        return result
    
    def _compute_d2d_capacity(self, relay_user: int, dest_user: int, link_id: str) -> Dict[str, Any]:
        """Compute D2D link capacity between two users"""
        # D2D uses lower power and simpler modulation
        d2d_tx_power = 20.0  # 20 dBm for D2D
        distance = np.linalg.norm(self.user_positions[relay_user] - self.user_positions[dest_user])
        
        # Check D2D range limit
        max_d2d_range = 100.0  # 100m maximum D2D range
        if distance > max_d2d_range:
            return {'data_rate_mbps': 0.0, 'packets_per_slot': 0.0, 'sinr_db': -np.inf}
        
        # Simple D2D capacity model
        path_loss_db = self.channel_model.compute_path_loss(distance)
        shadowing_db = self.channel_model.compute_shadowing(link_id)
        
        # D2D SINR
        noise_power_dbm = -174.0 + 10 * np.log10(1e9) + 7.0  # Thermal noise + NF
        rss_dbm = d2d_tx_power - path_loss_db + shadowing_db
        sinr_db = rss_dbm - noise_power_dbm
        
        # Simple D2D rate mapping (conservative)
        if sinr_db >= 10:
            data_rate_mbps = 50.0
        elif sinr_db >= 5:
            data_rate_mbps = 20.0
        elif sinr_db >= 0:
            data_rate_mbps = 10.0
        else:
            data_rate_mbps = 0.0
        
        packets_per_slot = data_rate_mbps * 1e6 * 0.01 / (1500 * 8)
        
        return {
            'data_rate_mbps': data_rate_mbps,
            'packets_per_slot': packets_per_slot,
            'sinr_db': sinr_db
        }
    
    def _update_system_state(self, transmission_result: Dict[str, Any], action: List[int]):
        """Update system state based on transmission results"""
        user_select, relay_select, codebook_select, track_decision = action
        
        # Update queue lengths
        if transmission_result['packets_served'] > 0:
            self.queue_lengths[user_select] -= transmission_result['packets_served']
            self.queue_lengths[user_select] = max(0, self.queue_lengths[user_select])
        
        # Update beam tracking status
        if track_decision == 1:
            self.tracking_status[user_select] = min(1.0, self.tracking_status[user_select] + 0.1)
        else:
            # Beam retraining: reset tracking but update beam direction
            self.tracking_status[user_select] = 0.0
            # Optimize beam direction for selected codebook
            link_id = f"ap_user_{user_select}"
            optimal_angle, _ = self.channel_model.optimize_beam_direction(
                self.ap_position, self.user_positions[user_select], codebook_select, link_id
            )
            self.beam_directions[user_select] = optimal_angle
        
        # Update D2D indicators based on user proximity
        self._update_d2d_indicators()
    
    def _update_d2d_indicators(self):
        """Update D2D capability indicators based on user positions"""
        for i in range(self.num_users):
            # Check if user has potential D2D partners within range
            has_d2d_partner = False
            for j in range(self.num_users):
                if i != j:
                    distance = np.linalg.norm(self.user_positions[i] - self.user_positions[j])
                    if distance <= 100.0:  # D2D range
                        has_d2d_partner = True
                        break
            
            self.d2d_indicators[i] = 1.0 if has_d2d_partner else 0.1
    
    def _calculate_reward(self, transmission_result: Dict[str, Any], action: List[int]) -> float:
        """Calculate POMDP reward based on multiple objectives"""
        user_select, relay_select, codebook_select, track_decision = action
        
        # Primary objective: minimize queue lengths (delay proxy)
        queue_penalty = -np.sum(self.queue_lengths) * self.config.queue_penalty_weight
        
        # Secondary objective: maximize throughput
        throughput_reward = transmission_result['packets_served'] * self.config.throughput_reward_weight
        
        # Fairness objective: encourage serving users with high queues
        if transmission_result['packets_served'] > 0:
            fairness_bonus = self.queue_lengths[user_select] * self.config.fairness_weight
        else:
            fairness_bonus = 0.0
        
        # Beam tracking cost
        tracking_cost = track_decision * self.config.tracking_cost
        
        # Relay overhead penalty
        relay_penalty = transmission_result.get('relay_overhead', 0.0) * 0.1
        
        # Combine all reward components
        total_reward = (queue_penalty + throughput_reward + fairness_bonus - 
                       tracking_cost - relay_penalty)
        
        return total_reward
    
    def _update_metrics(self, transmission_result: Dict[str, Any]):
        """Update performance metrics"""
        self.total_packets_served += transmission_result['packets_served']
        self.total_delay += np.sum(self.queue_lengths)
        
        # Track per-user service
        if transmission_result['packets_served'] > 0:
            user_select = np.argmax(self.queue_lengths)  # Approximate
            self.user_service_count[user_select] += 1
    
    def _get_observation(self) -> np.ndarray:
        """Get POMDP observation (partial state information)"""
        # Normalize all components to [0, 1] range
        normalized_queues = self.queue_lengths / self.max_queue_size
        
        observation = np.concatenate([
            normalized_queues,      # Queue lengths
            self.d2d_indicators,    # D2D capability indicators
            self.tracking_status,   # Beam tracking status  
            self.channel_indicators # Channel quality indicators
        ])
        
        return observation.astype(np.float32)
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information for monitoring"""
        avg_delay = self.total_delay / max(1, self.episode_step)
        throughput = self.total_packets_served / max(1, self.episode_step)
        
        # Fairness metric (Jain's fairness index)
        service_counts = self.user_service_count + 1e-10  # Avoid division by zero
        fairness_index = (np.sum(service_counts)**2) / (self.num_users * np.sum(service_counts**2))
        
        return {
            'episode_step': self.episode_step,
            'total_queue_length': np.sum(self.queue_lengths),
            'average_delay': avg_delay,
            'throughput_packets_per_slot': throughput,
            'fairness_index': fairness_index,
            'channel_stats': self.channel_model.get_channel_statistics(),
            'user_positions': self.user_positions.copy(),
            'queue_lengths': self.queue_lengths.copy()
        }
    
    def render(self, mode: str = 'human'):
        """Render current state"""
        if mode == 'human':
            print(f"\nStep {self.episode_step}:")
            print(f"Queue lengths: {self.queue_lengths}")
            print(f"Channel indicators: {self.channel_indicators}")
            print(f"D2D indicators: {self.d2d_indicators}")
            print(f"Tracking status: {self.tracking_status}")
            
            info = self._get_info()
            print(f"Average delay: {info['average_delay']:.2f}")
            print(f"Throughput: {info['throughput_packets_per_slot']:.2f}")
            print(f"Fairness: {info['fairness_index']:.3f}")
            print("-" * 60)
    
    def close(self):
        """Clean up environment"""
        pass