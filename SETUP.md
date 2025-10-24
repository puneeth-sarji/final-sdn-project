# AI-SDN System Setup Guide

This guide provides step-by-step instructions to set up and run the AI-Powered Intelligent Traffic and Routing Management System in SDN.

## Prerequisites

### System Requirements
- **Operating System**: Ubuntu 18.04+ or macOS 10.14+
- **Python**: 3.7 or higher
- **Memory**: Minimum 8GB RAM (16GB recommended)
- **Storage**: At least 5GB free space
- **Network**: Internet connection for package installation

### Required Software
- Python 3.7+
- pip (Python package manager)
- Git
- sudo privileges (for Mininet installation)

## Installation Steps

### 1. Clone the Repository
```bash
git clone <repository-url>
cd SDN
```

### 2. Install Python Dependencies
```bash
# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# venv\Scripts\activate    # On Windows

# Install required packages
pip install -r requirements.txt
```

### 3. Install Mininet (Linux/macOS)

#### Ubuntu/Debian:
```bash
sudo apt-get update
sudo apt-get install mininet
```

#### macOS:
```bash
# Install using Homebrew
brew install mininet
```

#### Alternative - Install from source:
```bash
git clone https://github.com/mininet/mininet
cd mininet
sudo ./util/install.sh -a
```

### 4. Install Ryu Controller
```bash
pip install ryu
```

### 5. Verify Installation
```bash
# Test Python imports
python -c "import ryu, mininet, sklearn, tensorflow, torch"

# Test Mininet (requires sudo)
sudo mn --test pingall

# Test Ryu
ryu-manager --version
```

## Configuration

### 1. Environment Setup
```bash
# Set Python path
export PYTHONPATH=$PYTHONPATH:$(pwd)

# Create data directories
mkdir -p data models logs results
```

### 2. Configuration File
The system configuration is in `config.py`. Key settings include:

```python
# Network Configuration
NETWORK_CONFIG = {
    'controller_port': 6633,
    'stats_collection_interval': 5,
}

# Model Configuration
TRAFFIC_CLASSIFICATION = {
    'model_type': 'random_forest',  # or 'svm', 'neural_network'
}

REINFORCEMENT_LEARNING = {
    'algorithm': 'dqn',  # or 'q_learning'
}
```

### 3. Dataset Setup (Optional)
To use real datasets instead of synthetic data:

```bash
# Create dataset directories
mkdir -p data/CICIDS2017 data/UNSW-NB15

# Download datasets (links in documentation)
# Place CSV files in respective directories
```

## Quick Start

### Option 1: Complete Demo (Recommended)
```bash
# Train models and run full demonstration
sudo python demo.py --mode full --duration 300

# This will:
# 1. Train all AI models
# 2. Start the SDN controller
# 3. Create network topology
# 4. Generate traffic
# 5. Demonstrate AI capabilities
```

### Option 2: Step-by-Step Setup

#### Step 1: Train Models
```bash
# Train all models with synthetic data
python train_models.py --synthetic

# Or train specific models
python train_models.py --models traffic congestion routing
```

#### Step 2: Start Controller
```bash
# In terminal 1
ryu-manager ai_sdn_controller.py --verbose
```

#### Step 3: Start Network
```bash
# In terminal 2 (requires sudo)
sudo python network_topology.py mesh
```

#### Step 4: Monitor Performance (Optional)
```bash
# In terminal 3
python monitor.py --mode gui
```

## Usage Examples

### 1. Basic Traffic Classification
```python
from models.traffic_classifier import TrafficClassifier

# Load trained model
classifier = TrafficClassifier()
classifier.load_model()

# Classify traffic
flow_stats = {
    'packet_count': 150,
    'byte_count': 75000,
    'duration': 45,
    'protocol': 6,
    'src_port': 12345,
    'dst_port': 80
}

traffic_class, confidence = classifier.predict(flow_stats)
print(f"Traffic Type: {traffic_class} (Confidence: {confidence:.3f})")
```

### 2. Congestion Prediction
```python
from models.congestion_predictor import CongestionPredictor

# Load trained model
predictor = CongestionPredictor()
predictor.load_model()

# Predict congestion
network_stats = {
    'link_utilization': 0.75,
    'queue_length': 85,
    'packet_loss_rate': 0.02,
    'bandwidth_usage': 750.0,
    'latency': 35.0,
    'jitter': 5.5
}

congestion_prob, metrics = predictor.predict(network_stats)
print(f"Congestion Probability: {congestion_prob:.3f}")
```

### 3. Intelligent Routing
```python
from models.intelligent_routing import IntelligentRouter

# Load trained model
router = IntelligentRouter()
router.load_model()

# Make routing decision
congestion_probs = {
    ('s1', 's2'): 0.3,
    ('s1', 's3'): 0.7,
    ('s2', 's5'): 0.5
}

path, strategy = router.select_path('s1', 's5', 'Video', congestion_probs)
print(f"Selected Path: {' -> '.join(path)}")
print(f"Strategy: {strategy}")
```

## Network Topologies

The system supports multiple network topologies:

### 1. Mesh Topology
```bash
sudo python network_topology.py mesh
```
- 6 switches in mesh configuration
- 2 hosts per switch
- Multiple paths between nodes

### 2. Tree Topology
```bash
sudo python network_topology.py tree
```
- Hierarchical tree structure
- 3 levels deep, 2-way fanout
- Hosts at leaf nodes

### 3. Data Center Topology
```bash
sudo python network_topology.py datacenter
```
- Core-Aggregation-Edge architecture
- Simulates real data center network
- High-bandwidth core links

## Monitoring and Visualization

### 1. Real-time GUI Monitor
```bash
python monitor.py --mode gui
```
Features:
- Real-time performance metrics
- Historical trend analysis
- System status monitoring
- Alert notifications

### 2. Command-line Monitoring
```bash
python monitor.py --mode cli --interval 5
```

### 3. Performance Benchmarking
```bash
python demo.py --mode benchmark
```

## Troubleshooting

### Common Issues

#### 1. Permission Denied (Mininet)
```bash
# Ensure you're running with sudo
sudo python network_topology.py

# Or add user to sudo group
sudo usermod -a -G sudo $USER
```

#### 2. Controller Connection Failed
```bash
# Check if controller is running
ps aux | grep ryu

# Check port availability
netstat -ln | grep 6633

# Restart controller
pkill -f ryu-manager
ryu-manager ai_sdn_controller.py
```

#### 3. Model Loading Errors
```bash
# Retrain models
python train_models.py --synthetic

# Check model files
ls -la models/
```

#### 4. Import Errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall

# Check Python path
echo $PYTHONPATH
export PYTHONPATH=$PYTHONPATH:$(pwd)
```

#### 5. Mininet Cleanup
```bash
# Clean up Mininet state
sudo mn -c

# Kill remaining processes
sudo pkill -f mininet
```

### Performance Optimization

#### 1. Memory Usage
- Reduce buffer sizes in `config.py`
- Use smaller neural networks
- Limit history retention

#### 2. CPU Usage
- Adjust stats collection interval
- Use simpler ML models for real-time processing
- Enable multiprocessing for training

#### 3. Network Performance
- Tune OpenFlow timeouts
- Optimize flow rule installation
- Use appropriate QoS settings

## Advanced Configuration

### 1. Custom Datasets
```python
# In data_collector.py
def load_custom_dataset(self, dataset_path):
    # Implement custom dataset loading
    pass
```

### 2. Model Hyperparameters
```python
# In config.py
TRAFFIC_CLASSIFICATION = {
    'model_params': {
        'random_forest': {
            'n_estimators': 200,  # Increase for better accuracy
            'max_depth': 15,      # Adjust based on data complexity
        }
    }
}
```

### 3. Network Policies
```python
# In config.py
QOS_CONFIG = {
    'priority_classes': {
        'VoIP': {'priority': 1, 'min_bandwidth': 64, 'max_latency': 150},
        'Video': {'priority': 2, 'min_bandwidth': 1000, 'max_latency': 400},
        # Add custom traffic classes
    }
}
```

## Development

### 1. Adding New Models
1. Create model class in `models/`
2. Implement required methods: `train()`, `predict()`, `save_model()`, `load_model()`
3. Update `config.py` with model parameters
4. Add to training pipeline in `train_models.py`

### 2. Custom Traffic Types
1. Update `TRAFFIC_CLASSIFICATION['traffic_classes']` in `config.py`
2. Modify feature extraction in `data_collector.py`
3. Update QoS policies in `config.py`

### 3. New Routing Algorithms
1. Implement algorithm in `models/intelligent_routing.py`
2. Add to `REINFORCEMENT_LEARNING['actions']` in `config.py`
3. Update reward function as needed

## Testing

### 1. Unit Tests
```bash
# Run individual model tests
python -m models.traffic_classifier
python -m models.congestion_predictor
python -m models.intelligent_routing
```

### 2. Integration Tests
```bash
# Test full system
python demo.py --mode models
```

### 3. Performance Tests
```bash
# Benchmark models
python demo.py --mode benchmark
```

## Support

### Documentation
- `README.md`: Project overview
- `SETUP.md`: This setup guide
- Code comments: Inline documentation
- `results/`: Training reports and metrics

### Logs
- Controller logs: Check Ryu output
- Model training: `logs/training.log`
- System monitoring: `logs/monitor.log`

### Community
- Report issues on GitHub
- Contribute improvements via pull requests
- Share research results and extensions

## Next Steps

After successful setup:

1. **Experiment with different topologies** and traffic patterns
2. **Customize models** for your specific use case
3. **Integrate with real SDN hardware** (OpenFlow switches)
4. **Extend with additional ML models** (anomaly detection, etc.)
5. **Deploy in production environments** with proper security measures

## Research Extensions

The system provides a foundation for advanced research:

- **Federated Learning**: Multi-controller collaboration
- **Blockchain Integration**: Secure rule distribution
- **5G/Edge Computing**: Network slicing and edge AI
- **Quantum Networking**: Future network architectures
- **Explainable AI**: Interpretable routing decisions

For research collaboration and advanced features, please refer to the academic papers and research roadmap in the documentation.
