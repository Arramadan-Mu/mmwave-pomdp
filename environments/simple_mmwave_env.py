# environments/simple_mmwave_env.py

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Dict, Any
import torch

class SimpleMmWaveEnv(gym.Env):
    """
    Simple mmWave POMDP Environment for Joint User Scheduling and Link Configuration
    
    State Space: [queue_lengths, d2d_flags, tracking_flags, channel_quality]
    Action Space: [user_select, relay_select, codebook_select, track_decision]
    """
    
    def __init__(self, num_users: int = 5, num_codebooks: int = 8, max_queue_size: int = 50):
        super().__init__()
        
        # Environment parameters
        self.num_users = num_users
        self.num_codebooks = num_codebooks
        self.max_queue_size = max_queue_size
        self.slot_duration = 0.01  # 10ms slots
        self.packet_size = 1500 * 8  # 1500 bytes in bits
        
        # State space: [queue_lengths(5), d2d_flags(5), tracking_flags(5), channel_quality(5)]
        self.state_dim = 4 * num_users  # 20 total
        self.observation_space = spaces.Box(
            low=0.0, 
            high=100.0, 
            shape=(self.state_dim,), 
            dtype=np.float32
        )
        
        # Action space: [user_select, relay_select, codebook_select, track_decision]
        self.action_space = spaces.MultiDiscrete([
            num_users,      # Which user to schedule
            num_users,      # Which user as relay (can be same for direct)
            num_codebooks,  # Which codebook to use
            2              # Track beam (1) or retrain (0)
        ])
        
        # Network topology - users positioned in 500m x 500m area
        self.ap_position = np.array([250.0, 250.0, 10.0])  # Center, 10m height
        self.user_positions = None
        
        # Traffic parameters (different users have different traffic rates)
        self.traffic_rates = np.array([0.2, 0.6, 0.2, 0.2, 0.2])  # Packets per slot
        
        # System state
        self.queue_lengths = None
        self.d2d_flags = None
        self.tracking_flags = None
        self.channel_quality = None
        self.beam_directions = None
        
        # Performance tracking
        self.total_packets_served = 0
        self.total_delay = 0.0
        self.episode_step = 0
        
        # GPU support
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def reset(self, seed: int = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment to initial state"""
        super().reset(seed=seed)
        
        # Initialize user positions randomly in the area
        self.user_positions = self._initialize_user_positions()
        
        # Initialize queues (some users start with packets)
        self.queue_lengths = np.random.randint(0, 5, size=self.num_users).astype(np.float32)
        
        # Initialize D2D capabilities (all users can use D2D initially)
        self.d2d_flags = np.ones(self.num_users, dtype=np.float32)
        
        # Initialize beam tracking status (no beams tracked initially)
        self.tracking_flags = np.zeros(self.num_users, dtype=np.float32)
        
        # Initialize channel quality based on distances
        self.channel_quality = self._compute_initial_channel_quality()
        
        # Initialize beam directions (random initially)
        self.beam_directions = np.random.uniform(0, 2*np.pi, self.num_users)
        
        # Reset performance counters
        self.total_packets_served = 0
        self.total_delay = 0.0
        self.episode_step = 0
        
        return self._get_observation(), {}
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one environment step"""
        user_select, relay_select, codebook_select, track_decision = action
        
        # Update environment dynamics
        self._update_arrivals()
        self._update_mobility()
        self._update_channel_conditions()
        
        # Process the selected action
        packets_served = self._process_transmission(
            user_select, relay_select, codebook_select, track_decision
        )
        
        # Update queues
        if packets_served > 0:
            self.queue_lengths[user_select] = max(
                0, self.queue_lengths[user_select] - packets_served
            )
            self.total_packets_served += packets_served
        
        # Update beam tracking status
        if track_decision == 1:
            self.tracking_flags[user_select] = 1.0
        else:
            self.tracking_flags[user_select] = 0.0
            
        # Calculate reward
        reward = self._calculate_reward(packets_served)
        
        # Update delay statistics
        self.total_delay += np.sum(self.queue_lengths)
        
        # Check if episode is done
        self.episode_step += 1
        done = self.episode_step >= 1000  # 1000 time slots per episode
        
        info = {
            'packets_served': packets_served,
            'total_queue_length': np.sum(self.queue_lengths),
            'average_delay': self.total_delay / max(1, self.episode_step),
            'throughput': self.total_packets_served / max(1, self.episode_step)
        }
        
        return self._get_observation(), reward, done, False, info
    
    def _initialize_user_positions(self) -> np.ndarray:
        """Initialize user positions in mobility regions"""
        positions = np.zeros((self.num_users, 3))
        
        # Define mobility regions for different users
        regions = [
            ([50, 150], [50, 150]),    # User 0 region
            ([200, 400], [200, 400]),  # User 1 region (high traffic)
            ([50, 150], [200, 400]),   # User 2 region
            ([200, 400], [50, 150]),   # User 3 region
            ([300, 450], [300, 450])   # User 4 region
        ]
        
        for i, (x_range, y_range) in enumerate(regions):
            positions[i, 0] = np.random.uniform(x_range[0], x_range[1])
            positions[i, 1] = np.random.uniform(y_range[0], y_range[1])
            positions[i, 2] = 1.5  # 1.5m height
            
        return positions
    
    def _compute_initial_channel_quality(self) -> np.ndarray:
        """Compute initial channel quality based on distance"""
        distances = np.linalg.norm(
            self.user_positions - self.ap_position, axis=1
        )
        
        # Simple path loss model: quality inversely related to distance
        # Normalize to [0, 1] range
        max_distance = 500.0  # Maximum possible distance in our area
        channel_quality = 1.0 - (distances / max_distance)
        
        # Add some randomness for channel fading
        channel_quality += np.random.normal(0, 0.1, self.num_users)
        channel_quality = np.clip(channel_quality, 0.1, 1.0)
        
        return channel_quality.astype(np.float32)
    
    def _update_arrivals(self):
        """Update packet arrivals for each user"""
        arrivals = np.random.poisson(self.traffic_rates)
        self.queue_lengths += arrivals
        self.queue_lengths = np.clip(self.queue_lengths, 0, self.max_queue_size)
    
    def _update_mobility(self):
        """Update user positions (simple random walk)"""
        # Random movement within mobility regions
        movement = np.random.normal(0, 2.0, (self.num_users, 2))  # 2m std deviation
        self.user_positions[:, :2] += movement
        
        # Keep users within their regions (simple boundary reflection)
        self.user_positions[:, 0] = np.clip(self.user_positions[:, 0], 10, 490)
        self.user_positions[:, 1] = np.clip(self.user_positions[:, 1], 10, 490)
    
    def _update_channel_conditions(self):
        """Update channel quality based on new positions"""
        # Recompute distances
        distances = np.linalg.norm(
            self.user_positions - self.ap_position, axis=1
        )
        
        # Update channel quality with path loss and fading
        max_distance = 500.0
        base_quality = 1.0 - (distances / max_distance)
        
        # Add temporal channel fading
        fading = np.random.normal(0, 0.05, self.num_users)
        self.channel_quality = np.clip(base_quality + fading, 0.1, 1.0)
        
        # Add blockage events (5% probability per slot)
        blockage_events = np.random.random(self.num_users) < 0.05
        self.channel_quality[blockage_events] *= 0.3  # Severe blockage
    
    def _process_transmission(self, user_select: int, relay_select: int, 
                            codebook_select: int, track_decision: int) -> float:
        """Process transmission and return packets served"""
        if self.queue_lengths[user_select] == 0:
            return 0.0
            
        # Determine transmission mode
        if user_select == relay_select:
            # Direct transmission
            link_quality = self.channel_quality[user_select]
        else:
            # Relay transmission (geometric mean of two links)
            ap_relay_quality = self.channel_quality[relay_select]
            relay_user_quality = self._compute_d2d_quality(relay_select, user_select)
            link_quality = np.sqrt(ap_relay_quality * relay_user_quality)
        
        # Codebook effect (narrower beams = higher gain but need alignment)
        codebook_gain = self._compute_codebook_gain(codebook_select, user_select)
        effective_quality = link_quality * codebook_gain
        
        # Tracking benefit (10% improvement if tracking)
        if track_decision == 1 and self.tracking_flags[user_select] == 1:
            effective_quality *= 1.1
            
        # Convert quality to data rate (simple mapping)
        max_rate = 100e6  # 100 Mbps maximum
        data_rate = effective_quality * max_rate
        
        # Compute packets that can be served
        bits_per_slot = data_rate * self.slot_duration
        packets_served = min(
            self.queue_lengths[user_select],
            bits_per_slot / self.packet_size
        )
        
        return packets_served
    
    def _compute_d2d_quality(self, relay_user: int, dest_user: int) -> float:
        """Compute D2D link quality between two users"""
        distance = np.linalg.norm(
            self.user_positions[relay_user] - self.user_positions[dest_user]
        )
        
        # D2D has limited range
        max_d2d_distance = 100.0  # 100m maximum D2D range
        if distance > max_d2d_distance:
            return 0.1  # Very poor quality beyond range
            
        quality = 1.0 - (distance / max_d2d_distance)
        return max(0.1, quality)
    
    def _compute_codebook_gain(self, codebook_id: int, user_id: int) -> float:
        """Compute codebook gain based on beam alignment"""
        # Different codebooks have different beam widths
        beam_widths = np.linspace(120, 10, self.num_codebooks)  # degrees
        beam_width = beam_widths[codebook_id]
        
        # Compute beam alignment error (simplified)
        optimal_direction = np.arctan2(
            self.user_positions[user_id, 1] - self.ap_position[1],
            self.user_positions[user_id, 0] - self.ap_position[0]
        )
        
        alignment_error = abs(self.beam_directions[user_id] - optimal_direction)
        alignment_error = min(alignment_error, 2*np.pi - alignment_error)  # Wrap around
        
        # Gain based on whether user is within beam width
        if alignment_error <= np.radians(beam_width / 2):
            # Within beam: higher gain for narrower beams
            gain = 2.0 - (beam_width / 120.0)  # Narrower beams have higher gain
        else:
            # Outside beam: poor performance
            gain = 0.2
            
        return gain
    
    def _calculate_reward(self, packets_served: float) -> float:
        """Calculate reward based on queue lengths and throughput"""
        # Primary objective: minimize queue lengths (delay)
        queue_penalty = -np.sum(self.queue_lengths) * 0.1
        
        # Secondary objective: maximize throughput
        throughput_reward = packets_served * 1.0
        
        # Bonus for maintaining low overall queue lengths
        if np.sum(self.queue_lengths) < 10:
            low_queue_bonus = 5.0
        else:
            low_queue_bonus = 0.0
            
        total_reward = queue_penalty + throughput_reward + low_queue_bonus
        return total_reward
    
    def _get_observation(self) -> np.ndarray:
        """Construct observation vector"""
        observation = np.concatenate([
            self.queue_lengths / self.max_queue_size,  # Normalized queue lengths
            self.d2d_flags,                           # D2D capability flags
            self.tracking_flags,                      # Beam tracking status
            self.channel_quality                      # Channel quality indicators
        ])
        
        return observation.astype(np.float32)
    
    def render(self, mode: str = 'human'):
        """Render environment state"""
        if mode == 'human':
            print(f"Step {self.episode_step}:")
            print(f"Queue lengths: {self.queue_lengths}")
            print(f"Channel quality: {self.channel_quality}")
            print(f"Total delay: {self.total_delay / max(1, self.episode_step):.2f}")
            print(f"Throughput: {self.total_packets_served / max(1, self.episode_step):.2f}")
            print("-" * 50)
    
    def close(self):
        """Clean up environment"""
        pass