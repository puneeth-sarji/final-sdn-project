"""
Online Learning and Feedback Loop Module
Implements continuous learning and model adaptation for the AI-SDN system
"""

import numpy as np
import pandas as pd
import time
import threading
import logging
from collections import deque, defaultdict
from typing import Dict, List, Tuple, Any, Optional
import joblib
from datetime import datetime, timedelta

from models.traffic_classifier import TrafficClassifier
from models.congestion_predictor import CongestionPredictor
from models.intelligent_routing import IntelligentRouter
from config import *

class OnlineLearningManager:
    """
    Manages online learning and continuous adaptation of AI models
    """
    
    def __init__(self):
        self.models = {
            'traffic_classifier': None,
            'congestion_predictor': None,
            'intelligent_router': None
        }
        
        # Data buffers for online learning
        self.traffic_buffer = deque(maxlen=1000)
        self.congestion_buffer = deque(maxlen=1000)
        self.routing_buffer = deque(maxlen=1000)
        
        # Performance tracking
        self.performance_history = defaultdict(list)
        self.feedback_data = deque(maxlen=5000)
        
        # Learning parameters
        self.learning_active = False
        self.learning_thread = None
        self.update_interval = 300  # 5 minutes
        self.min_samples_for_update = 50
        
        # Adaptation thresholds
        self.performance_threshold = 0.1  # 10% performance drop triggers retraining
        self.drift_threshold = 0.15  # 15% accuracy drop indicates concept drift
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def initialize_models(self):
        """Initialize or load existing models"""
        try:
            # Load traffic classifier
            self.models['traffic_classifier'] = TrafficClassifier()
            self.models['traffic_classifier'].load_model()
            self.logger.info("Traffic classifier loaded")
            
            # Load congestion predictor
            self.models['congestion_predictor'] = CongestionPredictor()
            self.models['congestion_predictor'].load_model()
            self.logger.info("Congestion predictor loaded")
            
            # Load intelligent router
            self.models['intelligent_router'] = IntelligentRouter()
            self.models['intelligent_router'].load_model()
            self.logger.info("Intelligent router loaded")
            
        except Exception as e:
            self.logger.error(f"Error loading models: {e}")
            self.logger.info("Models will be trained when sufficient data is available")
    
    def start_online_learning(self):
        """Start the online learning process"""
        if self.learning_active:
            self.logger.warning("Online learning already active")
            return
        
        self.learning_active = True
        self.learning_thread = threading.Thread(target=self._learning_loop)
        self.learning_thread.daemon = True
        self.learning_thread.start()
        
        self.logger.info("Online learning started")
    
    def stop_online_learning(self):
        """Stop the online learning process"""
        self.learning_active = False
        if self.learning_thread:
            self.learning_thread.join(timeout=10)
        self.logger.info("Online learning stopped")
    
    def add_traffic_feedback(self, flow_features: Dict, predicted_class: str, 
                           actual_class: str, confidence: float):
        """Add traffic classification feedback"""
        feedback = {
            'timestamp': time.time(),
            'features': flow_features,
            'predicted': predicted_class,
            'actual': actual_class,
            'confidence': confidence,
            'correct': predicted_class == actual_class
        }
        
        self.traffic_buffer.append(feedback)
        self.feedback_data.append(('traffic', feedback))
        
        # Update performance metrics
        self.performance_history['traffic_accuracy'].append(feedback['correct'])
        
        # Keep only recent performance data
        if len(self.performance_history['traffic_accuracy']) > 1000:
            self.performance_history['traffic_accuracy'] = \
                self.performance_history['traffic_accuracy'][-1000:]
    
    def add_congestion_feedback(self, network_stats: Dict, predicted_congestion: float, 
                              actual_congestion: float):
        """Add congestion prediction feedback"""
        feedback = {
            'timestamp': time.time(),
            'features': network_stats,
            'predicted': predicted_congestion,
            'actual': actual_congestion,
            'error': abs(predicted_congestion - actual_congestion)
        }
        
        self.congestion_buffer.append(feedback)
        self.feedback_data.append(('congestion', feedback))
        
        # Update performance metrics
        self.performance_history['congestion_mae'].append(feedback['error'])
        
        # Keep only recent performance data
        if len(self.performance_history['congestion_mae']) > 1000:
            self.performance_history['congestion_mae'] = \
                self.performance_history['congestion_mae'][-1000:]
    
    def add_routing_feedback(self, state: Dict, action: str, reward: float, 
                           next_state: Dict, success: bool):
        """Add routing decision feedback"""
        feedback = {
            'timestamp': time.time(),
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'success': success
        }
        
        self.routing_buffer.append(feedback)
        self.feedback_data.append(('routing', feedback))
        
        # Update performance metrics
        self.performance_history['routing_success'].append(success)
        self.performance_history['routing_reward'].append(reward)
        
        # Keep only recent performance data
        for metric in ['routing_success', 'routing_reward']:
            if len(self.performance_history[metric]) > 1000:
                self.performance_history[metric] = \
                    self.performance_history[metric][-1000:]
    
    def _learning_loop(self):
        """Main online learning loop"""
        while self.learning_active:
            try:
                # Check if models need updating
                self._check_and_update_models()
                
                # Monitor performance and detect drift
                self._monitor_performance()
                
                # Sleep until next update
                time.sleep(self.update_interval)
                
            except Exception as e:
                self.logger.error(f"Error in learning loop: {e}")
                time.sleep(60)  # Wait a minute before retrying
    
    def _check_and_update_models(self):
        """Check if models need updating and perform updates"""
        # Update traffic classifier
        if (len(self.traffic_buffer) >= self.min_samples_for_update and 
            self.models['traffic_classifier']):
            self._update_traffic_classifier()
        
        # Update congestion predictor
        if (len(self.congestion_buffer) >= self.min_samples_for_update and 
            self.models['congestion_predictor']):
            self._update_congestion_predictor()
        
        # Update intelligent router
        if (len(self.routing_buffer) >= self.min_samples_for_update and 
            self.models['intelligent_router']):
            self._update_intelligent_router()
    
    def _update_traffic_classifier(self):
        """Update traffic classifier with new data"""
        try:
            self.logger.info("Updating traffic classifier...")
            
            # Prepare training data from buffer
            recent_data = list(self.traffic_buffer)[-self.min_samples_for_update:]
            
            # Extract features and labels
            X = []
            y = []
            
            for sample in recent_data:
                if sample['actual'] != 'Unknown':  # Only use labeled data
                    features = self.models['traffic_classifier'].extract_features(sample['features'])
                    X.append(features.flatten())
                    y.append(sample['actual'])
            
            if len(X) < 10:  # Need minimum samples
                return
            
            X = np.array(X)
            y = np.array(y)
            
            # Incremental learning (simplified approach)
            if hasattr(self.models['traffic_classifier'].model, 'partial_fit'):
                # For models that support incremental learning
                X_scaled, y_encoded = self.models['traffic_classifier'].preprocess_data(X, y)
                self.models['traffic_classifier'].model.partial_fit(X_scaled, y_encoded)
            else:
                # Retrain with recent data + some historical data
                self._retrain_traffic_classifier(X, y)
            
            # Save updated model
            self.models['traffic_classifier'].save_model()
            
            self.logger.info("Traffic classifier updated successfully")
            
        except Exception as e:
            self.logger.error(f"Error updating traffic classifier: {e}")
    
    def _retrain_traffic_classifier(self, new_X: np.ndarray, new_y: np.ndarray):
        """Retrain traffic classifier with new and historical data"""
        # This is a simplified retraining approach
        # In practice, you might want to maintain a larger historical dataset
        
        # For now, just train on new data
        metrics = self.models['traffic_classifier'].train(new_X, new_y, validation_split=0.1)
        self.logger.info(f"Traffic classifier retrained with accuracy: {metrics['accuracy']:.4f}")
    
    def _update_congestion_predictor(self):
        """Update congestion predictor with new data"""
        try:
            self.logger.info("Updating congestion predictor...")
            
            recent_data = list(self.congestion_buffer)[-self.min_samples_for_update:]
            
            # Update with online learning
            for sample in recent_data:
                self.models['congestion_predictor'].update_online(
                    sample['features'], 
                    sample['actual']
                )
            
            # Save updated model
            self.models['congestion_predictor'].save_model()
            
            self.logger.info("Congestion predictor updated successfully")
            
        except Exception as e:
            self.logger.error(f"Error updating congestion predictor: {e}")
    
    def _update_intelligent_router(self):
        """Update intelligent router with new experiences"""
        try:
            self.logger.info("Updating intelligent router...")
            
            recent_data = list(self.routing_buffer)[-self.min_samples_for_update:]
            
            # Add experiences to router's memory (for DQN)
            if (hasattr(self.models['intelligent_router'], 'agent') and 
                hasattr(self.models['intelligent_router'].agent, 'remember')):
                
                for sample in recent_data:
                    state = self._dict_to_state_vector(sample['state'])
                    next_state = self._dict_to_state_vector(sample['next_state'])
                    action = self._action_to_index(sample['action'])
                    
                    self.models['intelligent_router'].agent.remember(
                        state, action, sample['reward'], next_state, True
                    )
                
                # Perform experience replay
                for _ in range(10):  # Multiple replay steps
                    self.models['intelligent_router'].agent.replay()
            
            # Save updated model
            self.models['intelligent_router'].save_model()
            
            self.logger.info("Intelligent router updated successfully")
            
        except Exception as e:
            self.logger.error(f"Error updating intelligent router: {e}")
    
    def _dict_to_state_vector(self, state_dict: Dict) -> np.ndarray:
        """Convert state dictionary to vector for RL agent"""
        # This is a simplified conversion
        # In practice, you'd need to match the exact state representation
        features = []
        
        # Add traffic class features (one-hot encoded)
        traffic_classes = ['VoIP', 'Video', 'Web', 'FTP', 'P2P', 'Other']
        traffic_class = state_dict.get('traffic_class', 'Other')
        for tc in traffic_classes:
            features.append(1.0 if tc == traffic_class else 0.0)
        
        # Add network features
        features.extend([
            state_dict.get('congestion_probability', 0.1),
            state_dict.get('link_utilization', 0.1),
            state_dict.get('available_bandwidth', 1000.0) / 1000.0,  # Normalized
            state_dict.get('path_length', 3) / 10.0  # Normalized
        ])
        
        # Pad to expected size
        while len(features) < 20:  # Assuming state size of 20
            features.append(0.0)
        
        return np.array(features[:20])  # Truncate if too long
    
    def _action_to_index(self, action: str) -> int:
        """Convert action string to index"""
        actions = ['shortest_path', 'least_congested', 'load_balanced', 'qos_aware']
        try:
            return actions.index(action)
        except ValueError:
            return 0  # Default to shortest_path
    
    def _monitor_performance(self):
        """Monitor model performance and detect concept drift"""
        try:
            # Monitor traffic classification performance
            if len(self.performance_history['traffic_accuracy']) > 100:
                recent_accuracy = np.mean(self.performance_history['traffic_accuracy'][-100:])
                historical_accuracy = np.mean(self.performance_history['traffic_accuracy'][-500:-100])
                
                if historical_accuracy - recent_accuracy > self.drift_threshold:
                    self.logger.warning(f"Concept drift detected in traffic classification: "
                                      f"accuracy dropped from {historical_accuracy:.3f} to {recent_accuracy:.3f}")
                    self._handle_concept_drift('traffic_classifier')
            
            # Monitor congestion prediction performance
            if len(self.performance_history['congestion_mae']) > 100:
                recent_mae = np.mean(self.performance_history['congestion_mae'][-100:])
                historical_mae = np.mean(self.performance_history['congestion_mae'][-500:-100])
                
                if recent_mae - historical_mae > self.performance_threshold:
                    self.logger.warning(f"Performance degradation in congestion prediction: "
                                      f"MAE increased from {historical_mae:.3f} to {recent_mae:.3f}")
                    self._handle_concept_drift('congestion_predictor')
            
            # Monitor routing performance
            if len(self.performance_history['routing_success']) > 100:
                recent_success = np.mean(self.performance_history['routing_success'][-100:])
                historical_success = np.mean(self.performance_history['routing_success'][-500:-100])
                
                if historical_success - recent_success > self.performance_threshold:
                    self.logger.warning(f"Performance degradation in routing: "
                                      f"success rate dropped from {historical_success:.3f} to {recent_success:.3f}")
                    self._handle_concept_drift('intelligent_router')
            
        except Exception as e:
            self.logger.error(f"Error monitoring performance: {e}")
    
    def _handle_concept_drift(self, model_name: str):
        """Handle detected concept drift"""
        self.logger.info(f"Handling concept drift for {model_name}")
        
        if model_name == 'traffic_classifier':
            # Increase learning rate or trigger full retraining
            self._trigger_model_retraining('traffic_classifier')
        elif model_name == 'congestion_predictor':
            # Reset some model parameters or retrain
            self._trigger_model_retraining('congestion_predictor')
        elif model_name == 'intelligent_router':
            # Increase exploration or reset experience buffer
            if (hasattr(self.models['intelligent_router'], 'agent') and 
                hasattr(self.models['intelligent_router'].agent, 'epsilon')):
                self.models['intelligent_router'].agent.epsilon = min(0.3, 
                    self.models['intelligent_router'].agent.epsilon * 1.5)
                self.logger.info("Increased exploration rate for routing agent")
    
    def _trigger_model_retraining(self, model_name: str):
        """Trigger full model retraining"""
        self.logger.info(f"Triggering retraining for {model_name}")
        
        # This would typically involve:
        # 1. Collecting more training data
        # 2. Retraining the model with updated parameters
        # 3. Validating the new model
        # 4. Replacing the old model if performance improves
        
        # For now, just log the action
        self.logger.info(f"Model retraining triggered for {model_name} (implementation needed)")
    
    def get_performance_summary(self) -> Dict:
        """Get current performance summary"""
        summary = {}
        
        # Traffic classification metrics
        if self.performance_history['traffic_accuracy']:
            recent_accuracy = np.mean(self.performance_history['traffic_accuracy'][-100:])
            summary['traffic_classification'] = {
                'recent_accuracy': recent_accuracy,
                'total_samples': len(self.performance_history['traffic_accuracy'])
            }
        
        # Congestion prediction metrics
        if self.performance_history['congestion_mae']:
            recent_mae = np.mean(self.performance_history['congestion_mae'][-100:])
            summary['congestion_prediction'] = {
                'recent_mae': recent_mae,
                'total_samples': len(self.performance_history['congestion_mae'])
            }
        
        # Routing metrics
        if self.performance_history['routing_success']:
            recent_success = np.mean(self.performance_history['routing_success'][-100:])
            recent_reward = np.mean(self.performance_history['routing_reward'][-100:])
            summary['intelligent_routing'] = {
                'recent_success_rate': recent_success,
                'recent_avg_reward': recent_reward,
                'total_samples': len(self.performance_history['routing_success'])
            }
        
        # Buffer status
        summary['buffer_status'] = {
            'traffic_buffer_size': len(self.traffic_buffer),
            'congestion_buffer_size': len(self.congestion_buffer),
            'routing_buffer_size': len(self.routing_buffer),
            'total_feedback_samples': len(self.feedback_data)
        }
        
        return summary
    
    def save_performance_history(self, filepath: str = None):
        """Save performance history to file"""
        if filepath is None:
            filepath = f"{DATA_DIR}/performance_history.pkl"
        
        history_data = {
            'performance_history': dict(self.performance_history),
            'timestamp': time.time()
        }
        
        joblib.dump(history_data, filepath)
        self.logger.info(f"Performance history saved to {filepath}")
    
    def load_performance_history(self, filepath: str = None):
        """Load performance history from file"""
        if filepath is None:
            filepath = f"{DATA_DIR}/performance_history.pkl"
        
        try:
            history_data = joblib.load(filepath)
            self.performance_history = defaultdict(list, history_data['performance_history'])
            self.logger.info(f"Performance history loaded from {filepath}")
        except Exception as e:
            self.logger.error(f"Error loading performance history: {e}")


class FeedbackCollector:
    """
    Collects feedback from various sources for online learning
    """
    
    def __init__(self, online_manager: OnlineLearningManager):
        self.online_manager = online_manager
        self.collection_active = False
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def collect_network_feedback(self, network_state: Dict):
        """Collect feedback from network monitoring"""
        # This would integrate with network monitoring tools
        # to collect actual performance data
        
        # Example: collect link utilization feedback
        for link_id, stats in network_state.get('link_stats', {}).items():
            predicted_congestion = stats.get('predicted_congestion', 0.1)
            actual_utilization = stats.get('actual_utilization', 0.1)
            
            # Convert utilization to congestion probability
            actual_congestion = min(max(actual_utilization, 0.0), 1.0)
            
            self.online_manager.add_congestion_feedback(
                stats, predicted_congestion, actual_congestion
            )
    
    def collect_flow_feedback(self, flow_id: str, flow_data: Dict):
        """Collect feedback from flow analysis"""
        # This would analyze completed flows to determine actual traffic type
        
        predicted_class = flow_data.get('predicted_class', 'Other')
        confidence = flow_data.get('confidence', 0.5)
        
        # Determine actual class (simplified heuristic)
        actual_class = self._determine_actual_traffic_class(flow_data)
        
        if actual_class != 'Unknown':
            self.online_manager.add_traffic_feedback(
                flow_data.get('features', {}),
                predicted_class,
                actual_class,
                confidence
            )
    
    def _determine_actual_traffic_class(self, flow_data: Dict) -> str:
        """Determine actual traffic class using heuristics"""
        # This is a simplified approach
        # In practice, you might use DPI, user feedback, or other methods
        
        dst_port = flow_data.get('dst_port', 0)
        packet_size_mean = flow_data.get('packet_size_mean', 0)
        duration = flow_data.get('duration', 0)
        
        # Simple port-based classification for validation
        if dst_port in [80, 443, 8080]:
            return 'Web'
        elif dst_port in [20, 21]:
            return 'FTP'
        elif dst_port in [5060, 5061] or (packet_size_mean < 200 and duration > 10):
            return 'VoIP'
        elif packet_size_mean > 1000 and duration > 30:
            return 'Video'
        else:
            return 'Unknown'  # Can't determine reliably


if __name__ == "__main__":
    # Example usage
    print("Testing Online Learning Manager...")
    
    # Create online learning manager
    manager = OnlineLearningManager()
    manager.initialize_models()
    
    # Start online learning
    manager.start_online_learning()
    
    # Simulate some feedback
    for i in range(10):
        # Traffic classification feedback
        flow_features = {
            'packet_count': np.random.randint(10, 1000),
            'byte_count': np.random.randint(1000, 100000),
            'duration': np.random.uniform(1, 60),
            'protocol': 6,
            'src_port': np.random.randint(1024, 65535),
            'dst_port': 80
        }
        
        manager.add_traffic_feedback(
            flow_features, 'Web', 'Web', 0.9
        )
        
        # Congestion prediction feedback
        network_stats = {
            'link_utilization': np.random.uniform(0.1, 0.9),
            'queue_length': np.random.randint(0, 100),
            'packet_loss_rate': np.random.uniform(0, 0.05),
            'bandwidth_usage': np.random.uniform(100, 900),
            'latency': np.random.uniform(1, 50),
            'jitter': np.random.uniform(0, 10)
        }
        
        predicted_congestion = np.random.uniform(0.1, 0.8)
        actual_congestion = predicted_congestion + np.random.normal(0, 0.1)
        
        manager.add_congestion_feedback(
            network_stats, predicted_congestion, actual_congestion
        )
        
        time.sleep(0.1)
    
    # Get performance summary
    summary = manager.get_performance_summary()
    print(f"Performance Summary: {summary}")
    
    # Stop online learning
    manager.stop_online_learning()
    
    print("Online learning test completed!")
