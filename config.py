"""
Configuration file for AI-SDN Controller
Contains all hyperparameters and system settings
"""

import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")

# Create directories if they don't exist
for dir_path in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# Network Configuration
NETWORK_CONFIG = {
    "controller_port": 6633,
    "openflow_version": "1.3",
    "max_flows": 10000,
    "flow_timeout": 300,  # seconds
    "stats_collection_interval": 5,  # seconds
}

# Traffic Classification Model Configuration
TRAFFIC_CLASSIFICATION = {
    "model_type": "random_forest",  # 'random_forest', 'svm', 'neural_network'
    "features": [
        "packet_count",
        "byte_count",
        "duration",
        "packet_size_mean",
        "packet_size_std",
        "inter_arrival_time_mean",
        "inter_arrival_time_std",
        "protocol",
        "src_port",
        "dst_port",
        "tcp_flags",
    ],
    "traffic_classes": ["VoIP", "Video", "Web", "FTP", "P2P", "Attack", "Other"],
    "model_params": {
        "random_forest": {"n_estimators": 100, "max_depth": 10, "random_state": 42},
        "svm": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
        "neural_network": {
            "hidden_layers": [128, 64, 32],
            "activation": "relu",
            "dropout": 0.2,
            "epochs": 100,
            "batch_size": 32,
        },
    },
}

# Congestion Prediction Model Configuration
CONGESTION_PREDICTION = {
    "model_type": "regression",  # 'lstm', 'regression', 'arima'
    "features": [
        "link_utilization",
        "queue_length",
        "packet_loss_rate",
        "bandwidth_usage",
        "latency",
        "jitter",
    ],
    "prediction_window": 30,  # seconds ahead
    "history_window": 60,  # seconds of historical data
    "model_params": {
        "lstm": {
            "sequence_length": 10,
            "hidden_units": 50,
            "layers": 2,
            "dropout": 0.2,
            "epochs": 50,
            "batch_size": 16,
        },
        "regression": {
            "model": "linear",  # 'linear', 'polynomial', 'ridge'
            "degree": 2,  # for polynomial
        },
    },
}

# Reinforcement Learning Configuration
REINFORCEMENT_LEARNING = {
    "algorithm": "q_learning",  # 'dqn', 'q_learning', 'ppo'
    "state_features": [
        "traffic_class",
        "congestion_probability",
        "link_utilization",
        "path_length",
        "available_bandwidth",
        "current_latency",
    ],
    "actions": ["shortest_path", "least_congested", "load_balanced", "qos_aware"],
    "reward_function": {
        "latency_weight": -0.4,
        "throughput_weight": 0.3,
        "packet_loss_weight": -0.2,
        "load_balance_weight": 0.1,
    },
    "model_params": {
        "dqn": {
            "learning_rate": 0.001,
            "epsilon": 0.1,
            "epsilon_decay": 0.995,
            "epsilon_min": 0.01,
            "memory_size": 10000,
            "batch_size": 32,
            "target_update_freq": 100,
        },
        "q_learning": {
            "learning_rate": 0.1,
            "discount_factor": 0.95,
            "epsilon": 0.1,
            "epsilon_decay": 0.995,
        },
    },
}

# QoS Configuration
QOS_CONFIG = {
    "priority_classes": {
        "VoIP": {"priority": 1, "min_bandwidth": 64, "max_latency": 150},  # kbps, ms
        "Video": {"priority": 2, "min_bandwidth": 1000, "max_latency": 400},
        "Web": {"priority": 3, "min_bandwidth": 100, "max_latency": 1000},
        "FTP": {"priority": 4, "min_bandwidth": 50, "max_latency": 5000},
        "P2P": {"priority": 5, "min_bandwidth": 10, "max_latency": 10000},
        "Other": {"priority": 6, "min_bandwidth": 10, "max_latency": 10000},
    },
    "queue_sizes": {"high_priority": 1000, "medium_priority": 500, "low_priority": 100},
}

# Security Configuration
SECURITY_CONFIG = {
    "attack_threshold": 0.7,  # probability threshold for attack classification
    "rate_limiting": {
        "enabled": True,
        "max_packets_per_second": 1000,
        "burst_size": 100,
    },
    "blacklist_duration": 300,  # seconds
    "whitelist_enabled": False,
}

# Logging Configuration
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file_rotation": True,
    "max_file_size": "10MB",
    "backup_count": 5,
}

# Dataset Configuration
DATASET_CONFIG = {
    "cicids2017_path": os.path.join(DATA_DIR, "CICIDS2017"),
    "unsw_nb15_path": os.path.join(DATA_DIR, "UNSW-NB15"),
    "custom_data_path": os.path.join(DATA_DIR, "custom"),
    "train_test_split": 0.8,
    "validation_split": 0.1,
}

# Performance Monitoring
MONITORING_CONFIG = {
    "metrics_collection_interval": 10,  # seconds
    "performance_threshold": {
        "cpu_usage": 80,  # percentage
        "memory_usage": 80,  # percentage
        "response_time": 100,  # milliseconds
    },
    "alert_enabled": True,
}
