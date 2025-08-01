# channel/__init__.py

"""
Channel Models Package

This package contains various channel models for mmWave communications,
including statistical models and ray-tracing interfaces.
"""

from .statistical_channel import StatisticalChannelModel, ChannelParams

__all__ = ['StatisticalChannelModel', 'ChannelParams']

# ---