#!/usr/bin/env python3
"""
Basic Usage Examples for AI-SDN System
Demonstrates how to use individual components and integrate them
"""

import sys
import os
import time
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.traffic_classifier import TrafficClassifier, create_synthetic_data
from models.congestion_predictor import CongestionPredictor, create_synthetic_network_data
from models.intelligent_routing import IntelligentRouter
from online_learning import OnlineLearningManager
from data_collector import NetworkDataCollector

def example_traffic_classification():
    """Example: Traffic Classification"""
    print("=== Traffic Classification Example ===")
    
    # Create and train classifier
    classifier = TrafficClassifier(model_type='random_forest')
    
    # Generate synthetic training data
    print("Generating training data...")
    X, y = create_synthetic_data(5000)
    
    # Train the model
    print("Training classifier...")
    metrics = classifier.train(X, y)
    print(f"Training accuracy: {metrics['accuracy']:.4f}")
    
    # Save the model
    classifier.save_model()
    
    # Test predictions
    print("\nTesting predictions:")
    
    # Example 1: Web traffic
    web_flow = {
        'packet_count': 50,
        'byte_count': 25000,
        'duration': 15,
        'packet_sizes': [500, 600, 550, 580, 520],
        'inter_arrival_times': [0.1, 0.12, 0.09, 0.11],
        'protocol': 6,  # TCP
        'src_port': 12345,
        'dst_port': 80,  # HTTP
        'tcp_flags': 24
    }
    
    predicted_class, confidence = classifier.predict(web_flow)
    print(f"Web traffic prediction: {predicted_class} (confidence: {confidence:.3f})")
    
    # Example 2: VoIP traffic
    voip_flow = {
        'packet_count': 200,
        'byte_count': 12000,
        'duration': 60,
        'packet_sizes': [80, 85, 82, 78, 83],
        'inter_arrival_times': [0.02, 0.021, 0.019, 0.02],
        'protocol': 17,  # UDP
        'src_port': 5060,
        'dst_port': 5060,  # SIP
        'tcp_flags': 0
    }
    
    predicted_class, confidence = classifier.predict(voip_flow)
    print(f"VoIP traffic prediction: {predicted_class} (confidence: {confidence:.3f})")
    
    # Example 3: Video streaming
    video_flow = {
        'packet_count': 1000,
        'byte_count': 800000,
        'duration': 120,
        'packet_sizes': [1400, 1350, 1420, 1380, 1390],
        'inter_arrival_times': [0.033, 0.032, 0.034, 0.033],
        'protocol': 6,  # TCP
        'src_port': 54321,
        'dst_port': 1935,  # RTMP
        'tcp_flags': 24
    }
    
    predicted_class, confidence = classifier.predict(video_flow)
    print(f"Video traffic prediction: {predicted_class} (confidence: {confidence:.3f})")
    
    print("Traffic classification example completed!\n")


def example_congestion_prediction():
    """Example: Congestion Prediction"""
    print("=== Congestion Prediction Example ===")
    
    # Create and train predictor
    predictor = CongestionPredictor(model_type='lstm')
    
    # Generate synthetic network data
    print("Generating network data...")
    network_data = create_synthetic_network_data(100, 50)
    
    # Train the model
    print("Training congestion predictor...")
    metrics = predictor.train(network_data)
    print(f"Training metrics: {metrics}")
    
    # Save the model
    predictor.save_model()
    
    # Test predictions
    print("\nTesting congestion predictions:")
    
    # Example 1: Low utilization
    low_util_stats = {
        'link_utilization': 0.3,
        'queue_length': 20,
        'packet_loss_rate': 0.001,
        'bandwidth_usage': 300.0,
        'latency': 15.0,
        'jitter': 2.0
    }
    
    congestion_prob, metrics = predictor.predict(low_util_stats)
    print(f"Low utilization scenario: {congestion_prob:.3f} congestion probability")
    print(f"  Additional metrics: {metrics}")
    
    # Example 2: High utilization
    high_util_stats = {
        'link_utilization': 0.85,
        'queue_length': 90,
        'packet_loss_rate': 0.03,
        'bandwidth_usage': 850.0,
        'latency': 45.0,
        'jitter': 8.5
    }
    
    congestion_prob, metrics = predictor.predict(high_util_stats)
    print(f"High utilization scenario: {congestion_prob:.3f} congestion probability")
    print(f"  Additional metrics: {metrics}")
    
    # Example 3: Online learning update
    print("\nDemonstrating online learning...")
    actual_congestion = 0.9  # Observed high congestion
    predictor.update_online(high_util_stats, actual_congestion)
    print("Model updated with feedback")
    
    print("Congestion prediction example completed!\n")


def example_intelligent_routing():
    """Example: Intelligent Routing"""
    print("=== Intelligent Routing Example ===")
    
    # Create and train router
    router = IntelligentRouter(algorithm='dqn')
    
    # Train the routing agent
    print("Training intelligent router...")
    training_history = router.train(num_episodes=500)
    
    # Save the model
    router.save_model()
    
    # Test routing decisions
    print("\nTesting routing decisions:")
    
    # Define network congestion state
    congestion_probs = {
        ('s1', 's2'): 0.2,  # Low congestion
        ('s1', 's3'): 0.8,  # High congestion
        ('s2', 's4'): 0.4,  # Medium congestion
        ('s3', 's4'): 0.3,  # Low-medium congestion
        ('s2', 's5'): 0.6,  # Medium-high congestion
        ('s4', 's5'): 0.1   # Very low congestion
    }
    
    # Example 1: VoIP traffic (latency-sensitive)
    path, strategy = router.select_path('s1', 's5', 'VoIP', congestion_probs)
    print(f"VoIP routing: {' -> '.join(path)} using {strategy}")
    
    # Example 2: Video traffic (bandwidth-sensitive)
    path, strategy = router.select_path('s1', 's5', 'Video', congestion_probs)
    print(f"Video routing: {' -> '.join(path)} using {strategy}")
    
    # Example 3: FTP traffic (less sensitive)
    path, strategy = router.select_path('s1', 's5', 'FTP', congestion_probs)
    print(f"FTP routing: {' -> '.join(path)} using {strategy}")
    
    # Get performance metrics
    performance = router.get_performance_metrics()
    print(f"\nRouter performance: {performance}")
    
    print("Intelligent routing example completed!\n")


def example_integrated_system():
    """Example: Integrated AI-SDN System"""
    print("=== Integrated System Example ===")
    
    # Load all trained models
    print("Loading trained models...")
    
    # Traffic classifier
    classifier = TrafficClassifier()
    try:
        classifier.load_model()
        print("✓ Traffic classifier loaded")
    except:
        print("✗ Traffic classifier not found, training new one...")
        X, y = create_synthetic_data(1000)
        classifier.train(X, y)
        classifier.save_model()
        print("✓ Traffic classifier trained and saved")
    
    # Congestion predictor
    predictor = CongestionPredictor()
    try:
        predictor.load_model()
        print("✓ Congestion predictor loaded")
    except:
        print("✗ Congestion predictor not found, training new one...")
        network_data = create_synthetic_network_data(50, 30)
        predictor.train(network_data)
        predictor.save_model()
        print("✓ Congestion predictor trained and saved")
    
    # Intelligent router
    router = IntelligentRouter()
    try:
        router.load_model()
        print("✓ Intelligent router loaded")
    except:
        print("✗ Intelligent router not found, training new one...")
        router.train(num_episodes=200)
        router.save_model()
        print("✓ Intelligent router trained and saved")
    
    # Simulate integrated decision making
    print("\nSimulating integrated AI-SDN decision making...")
    
    # Simulate incoming flow
    incoming_flow = {
        'packet_count': 150,
        'byte_count': 120000,
        'duration': 45,
        'packet_sizes': [800, 850, 820, 880, 790],
        'inter_arrival_times': [0.033, 0.032, 0.034, 0.031],
        'protocol': 6,
        'src_port': 54321,
        'dst_port': 1935,
        'tcp_flags': 24
    }
    
    # Step 1: Classify traffic
    traffic_class, confidence = classifier.predict(incoming_flow)
    print(f"1. Traffic classified as: {traffic_class} (confidence: {confidence:.3f})")
    
    # Step 2: Predict network congestion
    current_network_state = {
        'link_utilization': 0.65,
        'queue_length': 70,
        'packet_loss_rate': 0.015,
        'bandwidth_usage': 650.0,
        'latency': 25.0,
        'jitter': 4.5
    }
    
    congestion_prob, cong_metrics = predictor.predict(current_network_state)
    print(f"2. Congestion probability: {congestion_prob:.3f}")
    print(f"   Network trend: {cong_metrics.get('trend', 'stable')}")
    
    # Step 3: Make routing decision
    link_congestion = {
        ('s1', 's2'): congestion_prob * 0.8,
        ('s1', 's3'): congestion_prob * 1.2,
        ('s2', 's4'): congestion_prob * 0.9,
        ('s3', 's4'): congestion_prob * 0.7
    }
    
    path, strategy = router.select_path('s1', 's4', traffic_class, link_congestion)
    print(f"3. Routing decision: {' -> '.join(path)} using {strategy}")
    
    # Step 4: Apply QoS based on traffic class
    qos_settings = {
        'VoIP': {'priority': 'high', 'max_latency': 150},
        'Video': {'priority': 'medium-high', 'max_latency': 400},
        'Web': {'priority': 'medium', 'max_latency': 1000},
        'FTP': {'priority': 'low', 'max_latency': 5000}
    }
    
    qos = qos_settings.get(traffic_class, qos_settings['Web'])
    print(f"4. QoS applied: {qos}")
    
    print("\nIntegrated system example completed!\n")


def example_online_learning():
    """Example: Online Learning and Adaptation"""
    print("=== Online Learning Example ===")
    
    # Create online learning manager
    online_manager = OnlineLearningManager()
    online_manager.initialize_models()
    
    # Start online learning
    online_manager.start_online_learning()
    print("Online learning started")
    
    # Simulate feedback over time
    print("Simulating network feedback...")
    
    for i in range(20):
        # Simulate traffic classification feedback
        flow_features = {
            'packet_count': 100 + i * 5,
            'byte_count': 50000 + i * 2000,
            'duration': 30 + i,
            'protocol': 6,
            'src_port': 12345,
            'dst_port': 80 if i % 3 == 0 else 443
        }
        
        predicted_class = 'Web'
        # Simulate some misclassifications
        actual_class = 'Web' if i % 8 != 0 else 'Video'
        confidence = 0.9 - (i % 5) * 0.05
        
        online_manager.add_traffic_feedback(
            flow_features, predicted_class, actual_class, confidence
        )
        
        # Simulate congestion prediction feedback
        network_stats = {
            'link_utilization': 0.4 + i * 0.02,
            'queue_length': 40 + i * 2,
            'packet_loss_rate': 0.01 + i * 0.0005,
            'bandwidth_usage': 400 + i * 20,
            'latency': 20 + i * 0.5,
            'jitter': 2 + i * 0.1
        }
        
        predicted_congestion = 0.4 + i * 0.02
        actual_congestion = predicted_congestion + np.random.normal(0, 0.05)
        
        online_manager.add_congestion_feedback(
            network_stats, predicted_congestion, actual_congestion
        )
        
        # Simulate routing feedback
        state = {
            'traffic_class': 'Web',
            'congestion_probability': predicted_congestion,
            'link_utilization': network_stats['link_utilization']
        }
        
        action = 'shortest_path' if i % 2 == 0 else 'least_congested'
        reward = np.random.uniform(-1, 1)  # Simplified reward
        success = reward > 0
        
        online_manager.add_routing_feedback(
            state, action, reward, state, success
        )
        
        if i % 5 == 0:
            print(f"  Processed {i+1} feedback samples...")
        
        time.sleep(0.1)  # Small delay to simulate real-time
    
    # Get performance summary
    summary = online_manager.get_performance_summary()
    print(f"\nOnline learning performance summary:")
    for component, metrics in summary.items():
        if isinstance(metrics, dict):
            print(f"  {component}:")
            for metric, value in metrics.items():
                if isinstance(value, float):
                    print(f"    {metric}: {value:.4f}")
                else:
                    print(f"    {metric}: {value}")
    
    # Stop online learning
    online_manager.stop_online_learning()
    print("Online learning stopped")
    
    print("Online learning example completed!\n")


def example_data_collection():
    """Example: Data Collection and Feature Extraction"""
    print("=== Data Collection Example ===")
    
    # Create data collector
    collector = NetworkDataCollector()
    
    # Load datasets (will use synthetic if real datasets not available)
    print("Loading datasets...")
    
    try:
        cicids_data = collector.load_dataset('cicids2017')
        print(f"CICIDS2017 dataset loaded: {cicids_data.shape[0]} samples")
        print(f"Traffic classes: {cicids_data['traffic_class'].value_counts().to_dict()}")
    except Exception as e:
        print(f"Error loading CICIDS2017: {e}")
    
    try:
        unsw_data = collector.load_dataset('unsw-nb15')
        print(f"UNSW-NB15 dataset loaded: {unsw_data.shape[0]} samples")
        print(f"Traffic classes: {unsw_data['traffic_class'].value_counts().to_dict()}")
    except Exception as e:
        print(f"Error loading UNSW-NB15: {e}")
    
    # Demonstrate real-time feature extraction
    print("\nDemonstrating real-time feature extraction...")
    
    from data_collector import RealTimeFeatureExtractor
    extractor = RealTimeFeatureExtractor(window_size=10)
    
    # Simulate flow samples
    for i in range(15):
        flow_features = {
            'packet_count': 50 + i * 10,
            'byte_count': 25000 + i * 5000,
            'duration': 10 + i * 2,
            'packets_per_second': 5 + i * 0.5
        }
        
        extractor.add_flow_sample('flow_1', flow_features)
        
        if i >= 5:  # Start extracting after some samples
            aggregated = extractor.get_flow_features('flow_1')
            if aggregated:
                print(f"  Sample {i}: Mean packet count = {aggregated.get('packet_count_mean', 0):.1f}")
    
    print("Data collection example completed!\n")


def main():
    """Run all examples"""
    print("AI-SDN System - Basic Usage Examples")
    print("=" * 50)
    
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    try:
        # Run examples
        example_traffic_classification()
        example_congestion_prediction()
        example_intelligent_routing()
        example_integrated_system()
        example_online_learning()
        example_data_collection()
        
        print("=" * 50)
        print("All examples completed successfully!")
        print("\nNext steps:")
        print("1. Run 'python train_models.py' to train models with more data")
        print("2. Run 'sudo python demo.py --mode full' for complete system demo")
        print("3. Run 'python monitor.py --mode gui' for real-time monitoring")
        print("4. See SETUP.md for detailed installation and usage instructions")
        
    except KeyboardInterrupt:
        print("\nExamples interrupted by user")
    except Exception as e:
        print(f"\nError running examples: {e}")
        print("Please check the setup and try again")


if __name__ == "__main__":
    main()
