#!/usr/bin/env python3
"""
AI-SDN System Demonstration Script
Comprehensive demo showing all system capabilities
"""

import os
import sys
import time
import subprocess
import threading
import signal
import argparse
from typing import Dict, List, Optional
import logging

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.traffic_classifier import TrafficClassifier, create_synthetic_data
from models.congestion_predictor import CongestionPredictor, create_synthetic_network_data
from models.intelligent_routing import IntelligentRouter
from online_learning import OnlineLearningManager
from data_collector import NetworkDataCollector
from network_topology import AISDNTopology
from train_models import ModelTrainingPipeline

class AISDNDemo:
    """
    Complete demonstration of the AI-SDN system
    """
    
    def __init__(self):
        self.processes = []
        self.demo_active = False
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Signal handler for clean shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        self.logger.info("Received shutdown signal, cleaning up...")
        self.cleanup()
        sys.exit(0)
    
    def setup_environment(self):
        """Set up the demonstration environment"""
        self.logger.info("Setting up AI-SDN demonstration environment...")
        
        # Create necessary directories
        dirs = ['data', 'models', 'logs', 'results']
        for dir_name in dirs:
            os.makedirs(dir_name, exist_ok=True)
        
        self.logger.info("Environment setup complete")
    
    def train_models(self, use_synthetic: bool = True):
        """Train all AI models"""
        self.logger.info("Training AI models...")
        
        pipeline = ModelTrainingPipeline(use_synthetic=use_synthetic)
        results = pipeline.run_full_training_pipeline()
        
        self.logger.info("Model training completed")
        return results
    
    def test_individual_models(self):
        """Test individual model components"""
        self.logger.info("Testing individual model components...")
        
        # Test Traffic Classifier
        self.logger.info("Testing Traffic Classifier...")
        classifier = TrafficClassifier()
        
        try:
            classifier.load_model()
            
            # Test prediction
            test_flow = {
                'packet_count': 150,
                'byte_count': 75000,
                'duration': 45,
                'packet_sizes': [500, 600, 550, 580],
                'inter_arrival_times': [0.033, 0.032, 0.034],
                'protocol': 6,
                'src_port': 12345,
                'dst_port': 80,
                'tcp_flags': 24
            }
            
            predicted_class, confidence = classifier.predict(test_flow)
            self.logger.info(f"Traffic Classification: {predicted_class} (confidence: {confidence:.3f})")
            
        except Exception as e:
            self.logger.error(f"Traffic classifier test failed: {e}")
        
        # Test Congestion Predictor
        self.logger.info("Testing Congestion Predictor...")
        predictor = CongestionPredictor()
        
        try:
            predictor.load_model()
            
            # Test prediction
            test_stats = {
                'link_utilization': 0.75,
                'queue_length': 85,
                'packet_loss_rate': 0.02,
                'bandwidth_usage': 750.0,
                'latency': 35.0,
                'jitter': 5.5
            }
            
            congestion_prob, metrics = predictor.predict(test_stats)
            self.logger.info(f"Congestion Prediction: {congestion_prob:.3f} probability")
            self.logger.info(f"Additional metrics: {metrics}")
            
        except Exception as e:
            self.logger.error(f"Congestion predictor test failed: {e}")
        
        # Test Intelligent Router
        self.logger.info("Testing Intelligent Router...")
        router = IntelligentRouter()
        
        try:
            router.load_model()
            
            # Test routing decision
            congestion_probs = {
                ('s1', 's2'): 0.3,
                ('s1', 's3'): 0.7,
                ('s2', 's5'): 0.5,
                ('s3', 's6'): 0.2
            }
            
            path, strategy = router.select_path('s1', 's6', 'Video', congestion_probs)
            self.logger.info(f"Routing Decision: {' -> '.join(path)} using {strategy}")
            
            performance = router.get_performance_metrics()
            self.logger.info(f"Router Performance: {performance}")
            
        except Exception as e:
            self.logger.error(f"Intelligent router test failed: {e}")
        
        self.logger.info("Individual model testing completed")
    
    def start_controller(self):
        """Start the Ryu SDN controller"""
        self.logger.info("Starting AI-SDN Controller...")
        
        try:
            # Start Ryu controller
            controller_cmd = ['ryu-manager', 'ai_sdn_controller.py', '--verbose']
            controller_process = subprocess.Popen(
                controller_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=os.path.dirname(os.path.abspath(__file__))
            )
            
            self.processes.append(('controller', controller_process))
            self.logger.info("AI-SDN Controller started successfully")
            
            # Wait a moment for controller to initialize
            time.sleep(3)
            
            return controller_process
            
        except Exception as e:
            self.logger.error(f"Failed to start controller: {e}")
            return None
    
    def start_network_simulation(self, topology_type: str = 'mesh'):
        """Start Mininet network simulation"""
        self.logger.info(f"Starting {topology_type} network simulation...")
        
        try:
            # Create topology
            topo = AISDNTopology()
            
            if topology_type == 'mesh':
                net = topo.create_mesh_topology(num_switches=6, hosts_per_switch=2)
            elif topology_type == 'tree':
                net = topo.create_tree_topology(depth=3, fanout=2)
            elif topology_type == 'datacenter':
                net = topo.create_datacenter_topology()
            else:
                self.logger.error(f"Unknown topology type: {topology_type}")
                return None
            
            # Start network
            topo.start_network()
            
            # Start iperf servers for traffic generation
            topo.start_iperf_servers()
            
            self.logger.info("Network simulation started successfully")
            return topo
            
        except Exception as e:
            self.logger.error(f"Failed to start network simulation: {e}")
            return None
    
    def run_traffic_simulation(self, network_topo, duration: int = 120):
        """Run traffic simulation"""
        self.logger.info(f"Running traffic simulation for {duration} seconds...")
        
        try:
            # Generate mixed traffic
            traffic_thread = threading.Thread(
                target=network_topo.generate_traffic,
                args=(duration, ['web', 'video', 'voip', 'ftp', 'p2p'])
            )
            traffic_thread.daemon = True
            traffic_thread.start()
            
            # Monitor traffic for the duration
            start_time = time.time()
            while time.time() - start_time < duration:
                self.logger.info(f"Traffic simulation running... {int(time.time() - start_time)}/{duration}s")
                time.sleep(10)
            
            traffic_thread.join(timeout=10)
            self.logger.info("Traffic simulation completed")
            
        except Exception as e:
            self.logger.error(f"Traffic simulation failed: {e}")
    
    def demonstrate_online_learning(self):
        """Demonstrate online learning capabilities"""
        self.logger.info("Demonstrating online learning...")
        
        try:
            # Create online learning manager
            online_manager = OnlineLearningManager()
            online_manager.initialize_models()
            online_manager.start_online_learning()
            
            # Simulate feedback for 30 seconds
            self.logger.info("Simulating network feedback...")
            
            for i in range(30):
                # Simulate traffic classification feedback
                flow_features = {
                    'packet_count': 100 + i * 10,
                    'byte_count': 50000 + i * 1000,
                    'duration': 30 + i,
                    'protocol': 6,
                    'src_port': 12345,
                    'dst_port': 80 if i % 2 == 0 else 443
                }
                
                predicted_class = 'Web'
                actual_class = 'Web' if i % 10 != 0 else 'Video'  # 10% misclassification
                confidence = 0.9 - (i % 10) * 0.05
                
                online_manager.add_traffic_feedback(
                    flow_features, predicted_class, actual_class, confidence
                )
                
                # Simulate congestion prediction feedback
                network_stats = {
                    'link_utilization': 0.5 + i * 0.01,
                    'queue_length': 50 + i,
                    'packet_loss_rate': 0.01 + i * 0.001,
                    'bandwidth_usage': 500 + i * 10,
                    'latency': 20 + i * 0.5,
                    'jitter': 2 + i * 0.1
                }
                
                predicted_congestion = 0.5 + i * 0.01
                actual_congestion = predicted_congestion + (i % 5 - 2) * 0.05
                
                online_manager.add_congestion_feedback(
                    network_stats, predicted_congestion, actual_congestion
                )
                
                time.sleep(1)
            
            # Get performance summary
            summary = online_manager.get_performance_summary()
            self.logger.info(f"Online Learning Performance: {summary}")
            
            # Stop online learning
            online_manager.stop_online_learning()
            
            self.logger.info("Online learning demonstration completed")
            
        except Exception as e:
            self.logger.error(f"Online learning demonstration failed: {e}")
    
    def run_performance_benchmark(self):
        """Run performance benchmarks"""
        self.logger.info("Running performance benchmarks...")
        
        try:
            # Benchmark traffic classification
            self.logger.info("Benchmarking traffic classification...")
            classifier = TrafficClassifier()
            classifier.load_model()
            
            # Generate test data
            X_test, y_test = create_synthetic_data(1000)
            
            # Measure prediction time
            start_time = time.time()
            predictions = []
            
            for i in range(len(X_test)):
                flow_stats = {
                    'packet_count': X_test[i][0],
                    'byte_count': X_test[i][1],
                    'duration': X_test[i][2],
                    'packet_sizes': [X_test[i][3]],
                    'inter_arrival_times': [X_test[i][5]],
                    'protocol': int(X_test[i][7]),
                    'src_port': int(X_test[i][8]),
                    'dst_port': int(X_test[i][9]),
                    'tcp_flags': int(X_test[i][10])
                }
                
                pred_class, confidence = classifier.predict(flow_stats)
                predictions.append(pred_class)
            
            classification_time = time.time() - start_time
            avg_time_per_prediction = classification_time / len(X_test) * 1000  # ms
            
            self.logger.info(f"Traffic Classification Benchmark:")
            self.logger.info(f"  - Total time: {classification_time:.3f}s")
            self.logger.info(f"  - Average per prediction: {avg_time_per_prediction:.3f}ms")
            self.logger.info(f"  - Throughput: {len(X_test)/classification_time:.1f} predictions/s")
            
            # Benchmark congestion prediction
            self.logger.info("Benchmarking congestion prediction...")
            predictor = CongestionPredictor()
            predictor.load_model()
            
            # Generate test network data
            network_data = create_synthetic_network_data(10, 100)
            
            start_time = time.time()
            for i in range(100):
                stats = {
                    'link_utilization': network_data[i][0],
                    'queue_length': network_data[i][1],
                    'packet_loss_rate': network_data[i][2],
                    'bandwidth_usage': network_data[i][3],
                    'latency': network_data[i][4],
                    'jitter': network_data[i][5]
                }
                
                congestion_prob, metrics = predictor.predict(stats)
            
            prediction_time = time.time() - start_time
            avg_time_per_prediction = prediction_time / 100 * 1000  # ms
            
            self.logger.info(f"Congestion Prediction Benchmark:")
            self.logger.info(f"  - Total time: {prediction_time:.3f}s")
            self.logger.info(f"  - Average per prediction: {avg_time_per_prediction:.3f}ms")
            self.logger.info(f"  - Throughput: {100/prediction_time:.1f} predictions/s")
            
            self.logger.info("Performance benchmarking completed")
            
        except Exception as e:
            self.logger.error(f"Performance benchmarking failed: {e}")
    
    def run_full_demo(self, duration: int = 300, topology: str = 'mesh'):
        """Run the complete AI-SDN demonstration"""
        self.logger.info("Starting complete AI-SDN system demonstration...")
        self.demo_active = True
        
        try:
            # Step 1: Setup environment
            self.setup_environment()
            
            # Step 2: Train models (if not already trained)
            self.logger.info("Checking for trained models...")
            try:
                # Try to load existing models
                classifier = TrafficClassifier()
                classifier.load_model()
                self.logger.info("Found existing trained models")
            except:
                self.logger.info("No trained models found, training new ones...")
                self.train_models(use_synthetic=True)
            
            # Step 3: Test individual components
            self.test_individual_models()
            
            # Step 4: Start controller
            controller = self.start_controller()
            if not controller:
                self.logger.error("Failed to start controller, aborting demo")
                return
            
            # Step 5: Start network simulation
            network_topo = self.start_network_simulation(topology)
            if not network_topo:
                self.logger.error("Failed to start network simulation, aborting demo")
                return
            
            # Step 6: Run traffic simulation
            traffic_duration = min(duration - 60, 120)  # Leave time for other demos
            self.run_traffic_simulation(network_topo, traffic_duration)
            
            # Step 7: Demonstrate online learning
            self.demonstrate_online_learning()
            
            # Step 8: Run performance benchmarks
            self.run_performance_benchmark()
            
            self.logger.info("Complete AI-SDN demonstration finished successfully!")
            
            # Keep running for interactive exploration
            self.logger.info("Demo completed. Network is still running for exploration.")
            self.logger.info("Press Ctrl+C to stop the demo.")
            
            # Run CLI for interactive exploration
            if network_topo and network_topo.net:
                network_topo.run_cli()
            
        except KeyboardInterrupt:
            self.logger.info("Demo interrupted by user")
        except Exception as e:
            self.logger.error(f"Demo failed: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up processes and resources"""
        self.logger.info("Cleaning up demo resources...")
        
        # Stop all processes
        for name, process in self.processes:
            try:
                self.logger.info(f"Stopping {name}...")
                process.terminate()
                process.wait(timeout=5)
            except:
                try:
                    process.kill()
                except:
                    pass
        
        # Clean up Mininet
        try:
            subprocess.run(['sudo', 'mn', '-c'], check=False, capture_output=True)
        except:
            pass
        
        self.demo_active = False
        self.logger.info("Cleanup completed")


def main():
    """Main demo function"""
    parser = argparse.ArgumentParser(description='AI-SDN System Demonstration')
    parser.add_argument('--mode', choices=['full', 'models', 'train', 'benchmark'], 
                       default='full', help='Demo mode to run')
    parser.add_argument('--duration', type=int, default=300, 
                       help='Demo duration in seconds (for full mode)')
    parser.add_argument('--topology', choices=['mesh', 'tree', 'datacenter'], 
                       default='mesh', help='Network topology to use')
    parser.add_argument('--synthetic', action='store_true', 
                       help='Use synthetic data for training')
    
    args = parser.parse_args()
    
    # Check if running as root (required for Mininet)
    if args.mode == 'full' and os.geteuid() != 0:
        print("Error: Full demo requires root privileges for Mininet")
        print("Please run: sudo python demo.py --mode full")
        sys.exit(1)
    
    demo = AISDNDemo()
    
    try:
        if args.mode == 'full':
            demo.run_full_demo(args.duration, args.topology)
        elif args.mode == 'models':
            demo.setup_environment()
            demo.test_individual_models()
        elif args.mode == 'train':
            demo.setup_environment()
            demo.train_models(args.synthetic)
        elif args.mode == 'benchmark':
            demo.setup_environment()
            demo.run_performance_benchmark()
        
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        print(f"Demo failed: {e}")
    finally:
        demo.cleanup()


if __name__ == "__main__":
    main()
