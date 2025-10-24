#!/usr/bin/env python3
"""
Simplified AI-SDN Demo - Core ML Components Only
Demonstrates traffic classification, congestion prediction, and routing without SDN dependencies
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class SimpleTrafficClassifier:
    """Simplified traffic classifier using scikit-learn only"""
    
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.classes = ['Web', 'Video', 'VoIP', 'FTP', 'P2P']
        
    def generate_synthetic_data(self, n_samples=1000):
        """Generate synthetic traffic data"""
        np.random.seed(42)
        data = []
        
        for _ in range(n_samples):
            # Choose random traffic class
            traffic_class = np.random.choice(self.classes)
            
            if traffic_class == 'Web':
                packet_count = np.random.normal(50, 20)
                byte_count = np.random.normal(25000, 10000)
                duration = np.random.normal(15, 5)
                protocol = 6  # TCP
                dst_port = np.random.choice([80, 443, 8080])
                
            elif traffic_class == 'Video':
                packet_count = np.random.normal(500, 200)
                byte_count = np.random.normal(500000, 200000)
                duration = np.random.normal(120, 30)
                protocol = 6  # TCP
                dst_port = np.random.choice([1935, 554, 8080])
                
            elif traffic_class == 'VoIP':
                packet_count = np.random.normal(200, 50)
                byte_count = np.random.normal(12000, 3000)
                duration = np.random.normal(60, 15)
                protocol = 17  # UDP
                dst_port = np.random.choice([5060, 5061, 1720])
                
            elif traffic_class == 'FTP':
                packet_count = np.random.normal(1000, 300)
                byte_count = np.random.normal(1000000, 500000)
                duration = np.random.normal(300, 100)
                protocol = 6  # TCP
                dst_port = np.random.choice([20, 21])
                
            else:  # P2P
                packet_count = np.random.normal(800, 400)
                byte_count = np.random.normal(800000, 400000)
                duration = np.random.normal(600, 200)
                protocol = np.random.choice([6, 17])
                dst_port = np.random.randint(1024, 65535)
            
            # Ensure positive values
            packet_count = max(1, packet_count)
            byte_count = max(100, byte_count)
            duration = max(1, duration)
            
            # Calculate derived features
            packets_per_second = packet_count / duration
            bytes_per_packet = byte_count / packet_count
            
            data.append([
                packet_count, byte_count, duration, protocol, dst_port,
                packets_per_second, bytes_per_packet, traffic_class
            ])
        
        columns = ['packet_count', 'byte_count', 'duration', 'protocol', 'dst_port',
                  'packets_per_second', 'bytes_per_packet', 'traffic_class']
        
        return pd.DataFrame(data, columns=columns)
    
    def train(self, data):
        """Train the classifier"""
        X = data.drop('traffic_class', axis=1)
        y = data['traffic_class']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Traffic Classifier Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return accuracy
    
    def predict(self, flow_features):
        """Predict traffic class for a flow"""
        features = np.array([[
            flow_features['packet_count'],
            flow_features['byte_count'],
            flow_features['duration'],
            flow_features['protocol'],
            flow_features['dst_port'],
            flow_features['packet_count'] / flow_features['duration'],
            flow_features['byte_count'] / flow_features['packet_count']
        ]])
        
        prediction = self.model.predict(features)[0]
        probabilities = self.model.predict_proba(features)[0]
        confidence = max(probabilities)
        
        return prediction, confidence


class SimpleCongestionPredictor:
    """Simplified congestion predictor"""
    
    def __init__(self):
        self.model = LinearRegression()
        
    def generate_network_data(self, n_samples=500):
        """Generate synthetic network data"""
        np.random.seed(42)
        data = []
        
        for _ in range(n_samples):
            # Network metrics
            link_utilization = np.random.uniform(0.1, 0.95)
            queue_length = np.random.uniform(10, 100)
            packet_loss_rate = np.random.uniform(0.001, 0.05)
            bandwidth_usage = link_utilization * 1000  # Mbps
            latency = 10 + link_utilization * 50  # Base latency + congestion impact
            jitter = 1 + link_utilization * 10
            
            # Congestion probability (target)
            congestion_prob = (
                0.3 * link_utilization +
                0.2 * (queue_length / 100) +
                0.3 * (packet_loss_rate * 20) +
                0.2 * (latency / 60)
            )
            congestion_prob = min(1.0, max(0.0, congestion_prob + np.random.normal(0, 0.1)))
            
            data.append([
                link_utilization, queue_length, packet_loss_rate,
                bandwidth_usage, latency, jitter, congestion_prob
            ])
        
        columns = ['link_utilization', 'queue_length', 'packet_loss_rate',
                  'bandwidth_usage', 'latency', 'jitter', 'congestion_prob']
        
        return pd.DataFrame(data, columns=columns)
    
    def train(self, data):
        """Train the congestion predictor"""
        X = data.drop('congestion_prob', axis=1)
        y = data['congestion_prob']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        mse = np.mean((y_test - y_pred) ** 2)
        mae = np.mean(np.abs(y_test - y_pred))
        
        print(f"Congestion Predictor MSE: {mse:.4f}")
        print(f"Congestion Predictor MAE: {mae:.4f}")
        
        return {'mse': mse, 'mae': mae}
    
    def predict(self, network_stats):
        """Predict congestion probability"""
        features = np.array([[
            network_stats['link_utilization'],
            network_stats['queue_length'],
            network_stats['packet_loss_rate'],
            network_stats['bandwidth_usage'],
            network_stats['latency'],
            network_stats['jitter']
        ]])
        
        congestion_prob = self.model.predict(features)[0]
        congestion_prob = max(0.0, min(1.0, congestion_prob))
        
        # Determine trend
        if congestion_prob < 0.3:
            trend = 'low'
        elif congestion_prob < 0.7:
            trend = 'medium'
        else:
            trend = 'high'
        
        return congestion_prob, {'trend': trend}


class SimpleIntelligentRouter:
    """Simplified intelligent router using rule-based decisions"""
    
    def __init__(self):
        self.routing_strategies = ['shortest_path', 'least_congested', 'load_balanced', 'qos_aware']
        self.performance_stats = {'successful_routes': 0, 'total_routes': 0}
        
    def select_path(self, src, dst, traffic_class, congestion_probs):
        """Select optimal path based on traffic class and network conditions"""
        self.performance_stats['total_routes'] += 1
        
        # Available paths (simplified)
        paths = [
            [src, 's2', dst],
            [src, 's3', dst],
            [src, 's2', 's4', dst],
            [src, 's3', 's4', dst]
        ]
        
        # Calculate path scores
        best_path = None
        best_score = float('-inf')
        strategy_used = 'shortest_path'
        
        for path in paths:
            score = 0
            
            # Base score (prefer shorter paths)
            score += 10 / len(path)
            
            # Congestion penalty
            for i in range(len(path) - 1):
                link = (path[i], path[i + 1])
                congestion = congestion_probs.get(link, 0.3)
                score -= congestion * 5
            
            # Traffic class specific adjustments
            if traffic_class == 'VoIP':
                # VoIP prefers low latency (shorter paths, less congested)
                strategy_used = 'qos_aware'
                score += 5 / len(path)  # Bonus for shorter paths
                
            elif traffic_class == 'Video':
                # Video prefers high bandwidth (less congested paths)
                strategy_used = 'least_congested'
                avg_congestion = np.mean([congestion_probs.get((path[i], path[i + 1]), 0.3) 
                                        for i in range(len(path) - 1)])
                score += (1 - avg_congestion) * 3
                
            elif traffic_class in ['FTP', 'P2P']:
                # Bulk traffic can use any available path
                strategy_used = 'load_balanced'
                
            if score > best_score:
                best_score = score
                best_path = path
        
        # Simulate success (higher score = higher success probability)
        success_prob = min(0.95, 0.5 + best_score / 20)
        if np.random.random() < success_prob:
            self.performance_stats['successful_routes'] += 1
        
        return best_path, strategy_used
    
    def get_performance_metrics(self):
        """Get routing performance metrics"""
        total = self.performance_stats['total_routes']
        successful = self.performance_stats['successful_routes']
        
        if total > 0:
            success_rate = successful / total
        else:
            success_rate = 0
        
        return {
            'success_rate': success_rate,
            'total_routes': total,
            'successful_routes': successful
        }


def demo_traffic_classification():
    """Demonstrate traffic classification"""
    print("=== Traffic Classification Demo ===")
    
    classifier = SimpleTrafficClassifier()
    
    # Generate and train
    print("Generating training data...")
    data = classifier.generate_synthetic_data(2000)
    
    print("Training classifier...")
    accuracy = classifier.train(data)
    
    # Test predictions
    print("\nTesting predictions:")
    
    test_flows = [
        {
            'name': 'Web Traffic',
            'packet_count': 45,
            'byte_count': 22000,
            'duration': 12,
            'protocol': 6,
            'dst_port': 80
        },
        {
            'name': 'Video Stream',
            'packet_count': 600,
            'byte_count': 600000,
            'duration': 150,
            'protocol': 6,
            'dst_port': 1935
        },
        {
            'name': 'VoIP Call',
            'packet_count': 180,
            'byte_count': 10800,
            'duration': 45,
            'protocol': 17,
            'dst_port': 5060
        }
    ]
    
    for flow in test_flows:
        prediction, confidence = classifier.predict(flow)
        print(f"{flow['name']}: {prediction} (confidence: {confidence:.3f})")
    
    print()


def demo_congestion_prediction():
    """Demonstrate congestion prediction"""
    print("=== Congestion Prediction Demo ===")
    
    predictor = SimpleCongestionPredictor()
    
    # Generate and train
    print("Generating network data...")
    data = predictor.generate_network_data(1000)
    
    print("Training predictor...")
    metrics = predictor.train(data)
    
    # Test predictions
    print("\nTesting predictions:")
    
    test_scenarios = [
        {
            'name': 'Low Load',
            'link_utilization': 0.25,
            'queue_length': 15,
            'packet_loss_rate': 0.002,
            'bandwidth_usage': 250,
            'latency': 18,
            'jitter': 2.5
        },
        {
            'name': 'High Load',
            'link_utilization': 0.85,
            'queue_length': 85,
            'packet_loss_rate': 0.025,
            'bandwidth_usage': 850,
            'latency': 52,
            'jitter': 9.2
        }
    ]
    
    for scenario in test_scenarios:
        congestion_prob, trend_info = predictor.predict(scenario)
        print(f"{scenario['name']}: {congestion_prob:.3f} congestion probability ({trend_info['trend']} risk)")
    
    print()


def demo_intelligent_routing():
    """Demonstrate intelligent routing"""
    print("=== Intelligent Routing Demo ===")
    
    router = SimpleIntelligentRouter()
    
    # Define network congestion state
    congestion_probs = {
        ('s1', 's2'): 0.2,
        ('s1', 's3'): 0.8,
        ('s2', 's5'): 0.4,
        ('s3', 's5'): 0.3,
        ('s2', 's4'): 0.6,
        ('s4', 's5'): 0.1
    }
    
    print("Testing routing decisions:")
    
    test_requests = [
        ('s1', 's5', 'VoIP'),
        ('s1', 's5', 'Video'),
        ('s1', 's5', 'FTP'),
        ('s1', 's5', 'Web')
    ]
    
    for src, dst, traffic_type in test_requests:
        path, strategy = router.select_path(src, dst, traffic_type, congestion_probs)
        print(f"{traffic_type}: {' -> '.join(path)} (strategy: {strategy})")
    
    # Show performance
    performance = router.get_performance_metrics()
    print(f"\nRouting Performance: {performance['success_rate']:.3f} success rate")
    print()


def demo_integrated_system():
    """Demonstrate integrated AI decision making"""
    print("=== Integrated AI-SDN System Demo ===")
    
    # Initialize components
    classifier = SimpleTrafficClassifier()
    predictor = SimpleCongestionPredictor()
    router = SimpleIntelligentRouter()
    
    # Quick training
    print("Training AI models...")
    
    traffic_data = classifier.generate_synthetic_data(1000)
    classifier.train(traffic_data)
    
    network_data = predictor.generate_network_data(500)
    predictor.train(network_data)
    
    print("\nSimulating integrated decision making...")
    
    # Simulate incoming flow
    incoming_flow = {
        'packet_count': 120,
        'byte_count': 96000,
        'duration': 40,
        'protocol': 6,
        'dst_port': 1935
    }
    
    # Step 1: Classify traffic
    traffic_class, confidence = classifier.predict(incoming_flow)
    print(f"1. Traffic classified as: {traffic_class} (confidence: {confidence:.3f})")
    
    # Step 2: Predict congestion
    network_state = {
        'link_utilization': 0.65,
        'queue_length': 70,
        'packet_loss_rate': 0.015,
        'bandwidth_usage': 650,
        'latency': 35,
        'jitter': 5.2
    }
    
    congestion_prob, trend_info = predictor.predict(network_state)
    print(f"2. Network congestion: {congestion_prob:.3f} probability ({trend_info['trend']} risk)")
    
    # Step 3: Make routing decision
    link_congestion = {
        ('s1', 's2'): congestion_prob * 0.8,
        ('s1', 's3'): congestion_prob * 1.2,
        ('s2', 's5'): congestion_prob * 0.9,
        ('s3', 's5'): congestion_prob * 0.7
    }
    
    path, strategy = router.select_path('s1', 's5', traffic_class, link_congestion)
    print(f"3. Routing decision: {' -> '.join(path)} (strategy: {strategy})")
    
    # Step 4: QoS recommendation
    qos_settings = {
        'VoIP': {'priority': 'high', 'max_latency': 150},
        'Video': {'priority': 'medium-high', 'max_latency': 400},
        'Web': {'priority': 'medium', 'max_latency': 1000},
        'FTP': {'priority': 'low', 'max_latency': 5000},
        'P2P': {'priority': 'low', 'max_latency': 10000}
    }
    
    qos = qos_settings.get(traffic_class, qos_settings['Web'])
    print(f"4. QoS settings: {qos}")
    
    print("\nAI-SDN decision making complete!")
    print()


def main():
    """Run the simplified demo"""
    print("AI-SDN System - Simplified Demo")
    print("=" * 50)
    print("This demo shows the core AI components without SDN dependencies")
    print()
    
    try:
        demo_traffic_classification()
        demo_congestion_prediction()
        demo_intelligent_routing()
        demo_integrated_system()
        
        print("=" * 50)
        print("Demo completed successfully!")
        print("\nNext steps:")
        print("1. Install full dependencies for complete SDN integration")
        print("2. Run 'python train_models.py' for advanced model training")
        print("3. See SETUP.md for full system installation")
        
    except Exception as e:
        print(f"Error during demo: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
