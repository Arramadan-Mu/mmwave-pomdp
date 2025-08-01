# channel/statistical_channel.py

import numpy as np
import torch
from typing import Tuple, List, Optional
from dataclasses import dataclass

@dataclass
class ChannelParams:
    """Channel model parameters"""
    frequency: float = 28e9  # 28 GHz
    tx_power_dbm: float = 30.0  # 30 dBm transmit power
    noise_figure_db: float = 7.0  # 7 dB noise figure
    noise_power_dbm: float = -174.0 + 10 * np.log10(1e9)  # Thermal noise for 1 GHz BW
    path_loss_exponent: float = 2.2  # mmWave path loss exponent
    shadowing_std: float = 8.0  # Log-normal shadowing standard deviation
    blockage_prob: float = 0.05  # Probability of blockage per time slot
    blockage_loss_db: float = 20.0  # Additional loss when blocked

class StatisticalChannelModel:
    """
    Statistical channel model for mmWave communications
    Implements path loss, shadowing, and blockage without ray-tracing complexity
    """
    
    def __init__(self, params: Optional[ChannelParams] = None, use_gpu: bool = True):
        self.params = params or ChannelParams()
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        
        # Speed of light
        self.c = 3e8
        self.wavelength = self.c / self.params.frequency
        
        # MCS (Modulation and Coding Scheme) lookup table
        # Maps SINR thresholds to data rates
        self.mcs_table = self._create_mcs_table()
        
        # Codebook patterns (beam widths and gains)
        self.codebook_patterns = self._create_codebook_patterns()
        
        # Channel memory for temporal correlation
        self.shadowing_memory = {}
        self.blockage_memory = {}
        
    def _create_mcs_table(self) -> List[Tuple[float, float]]:
        """Create MCS lookup table: (SINR_threshold_dB, data_rate_Mbps)"""
        return [
            (-10.0, 0.0),    # No connection
            (-5.0, 1.0),     # BPSK 1/3
            (0.0, 5.0),      # QPSK 1/2
            (5.0, 10.0),     # QPSK 3/4
            (10.0, 20.0),    # 16QAM 1/2
            (15.0, 30.0),    # 16QAM 3/4
            (20.0, 50.0),    # 64QAM 2/3
            (25.0, 100.0),   # 64QAM 5/6
            (30.0, 150.0),   # 256QAM 3/4
        ]
    
    def _create_codebook_patterns(self) -> List[dict]:
        """Create codebook patterns with different beam characteristics"""
        patterns = []
        
        # 8 different codebooks with varying beam widths
        beam_widths = np.linspace(120, 10, 8)  # From wide to narrow beams
        
        for i, width in enumerate(beam_widths):
            pattern = {
                'id': i,
                'beam_width_deg': width,
                'directivity_gain_db': 10 * np.log10(360 / width),  # Narrower = higher gain
                'num_beams': int(np.ceil(360 / width)),  # Number of beams to cover 360°
                'alignment_tolerance_deg': width / 4  # Quarter beam width tolerance
            }
            patterns.append(pattern)
            
        return patterns
    
    def compute_path_loss(self, distance_m: float) -> float:
        """Compute path loss in dB"""
        if distance_m < 1.0:
            distance_m = 1.0  # Avoid log(0)
            
        # mmWave path loss model (simplified 3GPP-like)
        # PL = 32.4 + 20*log10(fc_GHz) + n*log10(d_m)
        fc_ghz = self.params.frequency / 1e9
        path_loss_db = (32.4 + 20 * np.log10(fc_ghz) + 
                       self.params.path_loss_exponent * 10 * np.log10(distance_m))
        
        return path_loss_db
    
    def compute_shadowing(self, link_id: str, correlation_factor: float = 0.95) -> float:
        """Compute correlated log-normal shadowing"""
        if link_id not in self.shadowing_memory:
            # Initialize with random shadowing
            self.shadowing_memory[link_id] = np.random.normal(0, self.params.shadowing_std)
        else:
            # Update with temporal correlation
            old_shadowing = self.shadowing_memory[link_id]
            innovation = np.random.normal(0, self.params.shadowing_std * 
                                        np.sqrt(1 - correlation_factor**2))
            self.shadowing_memory[link_id] = correlation_factor * old_shadowing + innovation
            
        return self.shadowing_memory[link_id]
    
    def compute_blockage(self, link_id: str, distance_m: float) -> float:
        """Compute blockage loss with temporal correlation"""
        # Blockage probability increases with distance
        distance_factor = min(1.0, distance_m / 200.0)  # Normalize to 200m
        effective_blockage_prob = self.params.blockage_prob * distance_factor
        
        if link_id not in self.blockage_memory:
            # Initialize blockage state
            self.blockage_memory[link_id] = {
                'is_blocked': np.random.random() < effective_blockage_prob,
                'duration': 0
            }
        
        # Update blockage state with temporal correlation
        blockage_state = self.blockage_memory[link_id]
        
        if blockage_state['is_blocked']:
            blockage_state['duration'] += 1
            # Unblock with some probability (average blockage duration ~10 slots)
            if np.random.random() < 0.1:
                blockage_state['is_blocked'] = False
                blockage_state['duration'] = 0
        else:
            # Block with environment probability
            if np.random.random() < effective_blockage_prob:
                blockage_state['is_blocked'] = True
                blockage_state['duration'] = 1
        
        # Return blockage loss
        if blockage_state['is_blocked']:
            return self.params.blockage_loss_db
        else:
            return 0.0
    
    def compute_beam_gain(self, codebook_id: int, beam_id: int, 
                         target_angle_deg: float, current_beam_angle_deg: float) -> float:
        """Compute beam gain based on alignment"""
        if codebook_id >= len(self.codebook_patterns):
            codebook_id = 0  # Default to first codebook
            
        pattern = self.codebook_patterns[codebook_id]
        
        # Compute angular misalignment
        angle_error = abs(target_angle_deg - current_beam_angle_deg)
        angle_error = min(angle_error, 360 - angle_error)  # Take shorter path
        
        # Gain based on beam pattern
        if angle_error <= pattern['beam_width_deg'] / 2:
            # Within main lobe: full directivity gain
            gain_db = pattern['directivity_gain_db']
            
            # Additional gain for better alignment within beam
            alignment_factor = 1.0 - (angle_error / (pattern['beam_width_deg'] / 2))
            gain_db += 3.0 * alignment_factor  # Up to 3dB bonus for perfect alignment
        else:
            # Outside main lobe: side lobe gain (much lower)
            gain_db = -10.0  # Side lobe penalty
            
        return gain_db
    
    def compute_rss(self, tx_pos: np.ndarray, rx_pos: np.ndarray, 
                   codebook_id: int, beam_angle_deg: float, 
                   link_id: str) -> Tuple[float, float]:
        """
        Compute Received Signal Strength (RSS) and SINR
        
        Returns:
            rss_dbm: Received signal strength in dBm
            sinr_db: Signal-to-Interference-plus-Noise ratio in dB
        """
        # Compute distance
        distance = np.linalg.norm(tx_pos - rx_pos)
        
        # Compute target angle for optimal beam direction
        dx = rx_pos[0] - tx_pos[0]
        dy = rx_pos[1] - tx_pos[1]
        target_angle = np.degrees(np.arctan2(dy, dx))
        if target_angle < 0:
            target_angle += 360
        
        # Compute channel components
        path_loss_db = self.compute_path_loss(distance)
        shadowing_db = self.compute_shadowing(link_id)
        blockage_db = self.compute_blockage(link_id, distance)
        beam_gain_db = self.compute_beam_gain(codebook_id, 0, target_angle, beam_angle_deg)
        
        # Total received power
        rss_dbm = (self.params.tx_power_dbm - path_loss_db + 
                  shadowing_db - blockage_db + beam_gain_db)
        
        # Compute SINR (simplified - assume interference is thermal noise)
        noise_power_dbm = (self.params.noise_power_dbm + 
                          self.params.noise_figure_db)
        sinr_db = rss_dbm - noise_power_dbm
        
        return rss_dbm, sinr_db
    
    def select_mcs(self, sinr_db: float) -> Tuple[int, float]:
        """
        Select Modulation and Coding Scheme based on SINR
        
        Returns:
            mcs_index: Index of selected MCS
            data_rate_mbps: Achievable data rate in Mbps
        """
        for i, (threshold, rate) in enumerate(self.mcs_table):
            if sinr_db >= threshold:
                continue
            else:
                # Return previous MCS (the highest one we can support)
                if i == 0:
                    return 0, 0.0
                else:
                    return i-1, self.mcs_table[i-1][1]
        
        # If SINR is higher than all thresholds, use highest MCS
        return len(self.mcs_table)-1, self.mcs_table[-1][1]
    
    def compute_capacity(self, tx_pos: np.ndarray, rx_pos: np.ndarray,
                        codebook_id: int, beam_angle_deg: float,
                        link_id: str) -> dict:
        """
        Compute link capacity and related metrics
        
        Returns:
            Dictionary with capacity metrics
        """
        rss_dbm, sinr_db = self.compute_rss(tx_pos, rx_pos, codebook_id, 
                                           beam_angle_deg, link_id)
        
        mcs_index, data_rate_mbps = self.select_mcs(sinr_db)
        
        # Convert to bits per time slot (assuming 10ms slots)
        slot_duration_s = 0.01
        bits_per_slot = data_rate_mbps * 1e6 * slot_duration_s
        
        # Packet capacity (assuming 1500 byte packets)
        packet_size_bits = 1500 * 8
        packets_per_slot = bits_per_slot / packet_size_bits
        
        return {
            'rss_dbm': rss_dbm,
            'sinr_db': sinr_db,
            'mcs_index': mcs_index,
            'data_rate_mbps': data_rate_mbps,
            'bits_per_slot': bits_per_slot,
            'packets_per_slot': packets_per_slot,
            'link_id': link_id
        }
    
    def optimize_beam_direction(self, tx_pos: np.ndarray, rx_pos: np.ndarray,
                               codebook_id: int, link_id: str) -> Tuple[float, float]:
        """
        Find optimal beam direction for given codebook
        
        Returns:
            optimal_angle_deg: Optimal beam pointing direction
            max_sinr_db: Maximum achievable SINR
        """
        # Try different beam directions
        angle_candidates = np.linspace(0, 360, 36)  # 10-degree resolution
        best_sinr = -np.inf
        best_angle = 0.0
        
        for angle in angle_candidates:
            _, sinr = self.compute_rss(tx_pos, rx_pos, codebook_id, angle, link_id)
            if sinr > best_sinr:
                best_sinr = sinr
                best_angle = angle
        
        return best_angle, best_sinr
    
    def get_codebook_info(self, codebook_id: int) -> dict:
        """Get information about a specific codebook"""
        if codebook_id >= len(self.codebook_patterns):
            codebook_id = 0
        return self.codebook_patterns[codebook_id].copy()
    
    def reset_channel_memory(self, link_id: Optional[str] = None):
        """Reset channel memory for specific link or all links"""
        if link_id:
            self.shadowing_memory.pop(link_id, None)
            self.blockage_memory.pop(link_id, None)
        else:
            self.shadowing_memory.clear()
            self.blockage_memory.clear()
    
    def get_channel_statistics(self) -> dict:
        """Get current channel statistics"""
        stats = {
            'num_tracked_links': len(self.shadowing_memory),
            'blocked_links': sum(1 for state in self.blockage_memory.values() 
                               if state['is_blocked']),
            'average_shadowing': np.mean(list(self.shadowing_memory.values())) 
                               if self.shadowing_memory else 0.0,
            'blockage_rate': (sum(1 for state in self.blockage_memory.values() 
                                if state['is_blocked']) / 
                            max(1, len(self.blockage_memory)))
        }
        return stats