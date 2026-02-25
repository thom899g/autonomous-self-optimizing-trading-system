"""
Configuration management for the trading system.
Centralizes all configurable parameters with type hints and validation.
"""
import os
from dataclasses import dataclass, field
from typing import Optional, Dict, List
import logging
from datetime import datetime

@dataclass
class DataConfig:
    """Data ingestion and preprocessing configuration."""
    exchange: str = "binance"
    symbols: List[str] = field(default_factory=lambda: ["BTC/USDT", "ETH/USDT"])
    timeframe: str = "1h"
    lookback_periods: int = 1000
    train_test_split: float = 0.8
    feature_window: int = 50

@dataclass
class ModelConfig:
    """Neural network and RL model configuration."""
    state_dim: int = 10
    action_dim: int = 3  # [HOLD, BUY, SELL]
    hidden_layers: List[int] = field(default_factory=lambda: [256, 128, 64])
    learning_rate: float = 0.001
    gamma: float = 0.99  # RL discount factor
    epsilon_decay: float = 0.995
    memory_capacity: int = 10000
    batch_size: int = 64

@dataclass
class TradingConfig:
    """Trading execution and risk management configuration."""
    initial_balance: float = 10000.0
    max_position_size: float = 0.1  # 10% of balance
    stop_loss_pct: float = 0.02  # 2%
    take_profit_pct: float = 0.04  # 4%
    commission_rate: float = 0.001  # 0.1%

@dataclass
class SystemConfig:
    """System operation and monitoring configuration."""
    log_level: str = "INFO"
    firebase_project: Optional[str] = None
    save_interval: int = 100  # Save model every 100 episodes
    backtest_period: int = 30  # Days
    retrain_frequency: int = 24  # Hours

@dataclass
class Config:
    """Main configuration container with validation."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    
    def validate(self) -> None:
        """Validate all configuration parameters."""
        if not 0 < self.data.train_test_split < 1:
            raise ValueError("train_test_split must be between 0 and 1")
        if self.trading.max_position_size <= 0 or self.trading.max_position_size > 1:
            raise ValueError("max_position_size must be between 0 and 1")
        if self.system.log_level not in ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]:
            raise ValueError(f"Invalid log level: {self.system.log_level}")

# Global configuration instance
config = Config()