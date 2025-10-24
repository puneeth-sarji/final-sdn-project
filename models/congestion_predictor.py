"""
Congestion Prediction Model
Implements ML models to predict network congestion using LSTM and regression
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import logging
from typing import Dict, List, Tuple, Any, Optional
from collections import deque
import warnings
warnings.filterwarnings('ignore')

from config import CONGESTION_PREDICTION, MODELS_DIR

class CongestionPredictor:
    """
    Congestion Prediction using LSTM and Regression models
    Predicts network congestion probability based on historical data
    """
    
    def __init__(self, model_type: str = 'lstm'):
        self.model_type = model_type
        self.model = None
        self.scaler = MinMaxScaler()
        self.feature_names = CONGESTION_PREDICTION['features']
        self.prediction_window = CONGESTION_PREDICTION['prediction_window']
        self.history_window = CONGESTION_PREDICTION['history_window']
        self.sequence_length = CONGESTION_PREDICTION['model_params']['lstm']['sequence_length']
        self.is_trained = False
        
        # Historical data buffer
        self.history_buffer = deque(maxlen=1000)
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
    def _create_lstm_model(self, input_shape: Tuple[int, int]) -> keras.Model:
        """Create LSTM model for time series prediction"""
        params = CONGESTION_PREDICTION['model_params']['lstm']
        
        model = keras.Sequential([
            layers.LSTM(params['hidden_units'], 
                       return_sequences=True if params['layers'] > 1 else False,
                       input_shape=input_shape),
            layers.Dropout(params['dropout']),
        ])
        
        # Add additional LSTM layers if specified
        for i in range(1, params['layers']):
            return_sequences = i < params['layers'] - 1
            model.add(layers.LSTM(params['hidden_units'], return_sequences=return_sequences))
            model.add(layers.Dropout(params['dropout']))
        
        # Output layer
        model.add(layers.Dense(1, activation='sigmoid'))  # Probability output
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', 'mae']
        )
        
        return model
    
    def _create_regression_model(self) -> Any:
        """Create regression model"""
        params = CONGESTION_PREDICTION['model_params']['regression']
        
        if params['model'] == 'linear':
            return LinearRegression()
        elif params['model'] == 'ridge':
            return Ridge(alpha=1.0)
        else:
            raise ValueError(f"Unsupported regression model: {params['model']}")
    
    def extract_features(self, network_stats: Dict) -> np.ndarray:
        """
        Extract features from network statistics
        
        Args:
            network_stats: Dictionary containing network statistics
            
        Returns:
            Feature vector as numpy array
        """
        features = []
        
        # Link utilization (percentage)
        features.append(network_stats.get('link_utilization', 0.0))
        
        # Queue length (packets)
        features.append(network_stats.get('queue_length', 0))
        
        # Packet loss rate (percentage)
        features.append(network_stats.get('packet_loss_rate', 0.0))
        
        # Bandwidth usage (Mbps)
        features.append(network_stats.get('bandwidth_usage', 0.0))
        
        # Latency (milliseconds)
        features.append(network_stats.get('latency', 0.0))
        
        # Jitter (milliseconds)
        features.append(network_stats.get('jitter', 0.0))
        
        return np.array(features)
    
    def create_sequences(self, data: np.ndarray, sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training
        
        Args:
            data: Time series data
            sequence_length: Length of input sequences
            
        Returns:
            Input sequences and targets
        """
        X, y = [], []
        
        for i in range(len(data) - sequence_length):
            # Input sequence
            X.append(data[i:(i + sequence_length)])
            # Target (congestion probability)
            target = 1.0 if data[i + sequence_length][0] > 0.8 else 0.0  # Threshold-based labeling
            y.append(target)
        
        return np.array(X), np.array(y)
    
    def preprocess_data(self, X: np.ndarray, fit_transform: bool = False) -> np.ndarray:
        """
        Preprocess the input data
        
        Args:
            X: Feature matrix
            fit_transform: Whether to fit the scaler
            
        Returns:
            Preprocessed features
        """
        if fit_transform:
            return self.scaler.fit_transform(X)
        else:
            return self.scaler.transform(X)
    
    def train(self, network_data: np.ndarray, validation_split: float = 0.2) -> Dict:
        """
        Train the congestion prediction model
        
        Args:
            network_data: Time series network data
            validation_split: Fraction of data to use for validation
            
        Returns:
            Training metrics
        """
        self.logger.info(f"Training {self.model_type} model...")
        
        # Preprocess data
        data_scaled = self.preprocess_data(network_data, fit_transform=True)
        
        if self.model_type == 'lstm':
            # Create sequences for LSTM
            X, y = self.create_sequences(data_scaled, self.sequence_length)
            
            if len(X) == 0:
                raise ValueError("Not enough data to create sequences")
            
            # Split data
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=validation_split, random_state=42
            )
            
            # Create and train LSTM model
            input_shape = (X_train.shape[1], X_train.shape[2])
            self.model = self._create_lstm_model(input_shape)
            
            # Train model
            params = CONGESTION_PREDICTION['model_params']['lstm']
            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=params['epochs'],
                batch_size=params['batch_size'],
                verbose=1
            )
            
            # Evaluate
            val_loss, val_accuracy, val_mae = self.model.evaluate(X_val, y_val, verbose=0)
            y_pred = (self.model.predict(X_val) > 0.5).astype(int).flatten()
            
            metrics = {
                'val_loss': val_loss,
                'val_accuracy': val_accuracy,
                'val_mae': val_mae,
                'mse': mean_squared_error(y_val, y_pred),
                'r2_score': r2_score(y_val, y_pred)
            }
            
        else:  # Regression model
            # For regression, predict utilization directly
            X = data_scaled[:-1]  # All but last
            y = data_scaled[1:, 0]  # Next utilization value
            
            # Split data
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=validation_split, random_state=42
            )
            
            # Create and train regression model
            self.model = self._create_regression_model()
            self.model.fit(X_train, y_train)
            
            # Evaluate
            y_pred = self.model.predict(X_val)
            
            metrics = {
                'mse': mean_squared_error(y_val, y_pred),
                'mae': mean_absolute_error(y_val, y_pred),
                'r2_score': r2_score(y_val, y_pred)
            }
        
        self.is_trained = True
        self.logger.info(f"Model trained successfully. Metrics: {metrics}")
        
        return metrics
    
    def predict(self, network_stats: Dict) -> Tuple[float, Dict]:
        """
        Predict congestion probability for current network state
        
        Args:
            network_stats: Current network statistics
            
        Returns:
            Congestion probability and additional metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Extract features
        features = self.extract_features(network_stats)
        
        # Add to history buffer
        self.history_buffer.append(features)
        
        if self.model_type == 'lstm':
            # Need sequence of data for LSTM
            if len(self.history_buffer) < self.sequence_length:
                # Not enough history, return default prediction
                return 0.1, {'confidence': 0.0, 'trend': 'stable'}
            
            # Get recent sequence
            recent_data = np.array(list(self.history_buffer)[-self.sequence_length:])
            recent_data_scaled = self.preprocess_data(recent_data.reshape(1, -1))
            recent_data_scaled = recent_data_scaled.reshape(-1, len(self.feature_names))
            
            # Reshape for LSTM
            sequence = recent_data_scaled[-self.sequence_length:].reshape(1, self.sequence_length, -1)
            
            # Predict
            congestion_prob = float(self.model.predict(sequence)[0][0])
            
        else:  # Regression model
            # Preprocess current features
            features_scaled = self.preprocess_data(features.reshape(1, -1))
            
            # Predict utilization
            predicted_utilization = self.model.predict(features_scaled)[0]
            
            # Convert to congestion probability
            congestion_prob = min(max(predicted_utilization, 0.0), 1.0)
        
        # Calculate additional metrics
        additional_metrics = self._calculate_additional_metrics()
        
        return congestion_prob, additional_metrics
    
    def _calculate_additional_metrics(self) -> Dict:
        """Calculate additional prediction metrics"""
        if len(self.history_buffer) < 3:
            return {'confidence': 0.5, 'trend': 'stable'}
        
        # Calculate trend
        recent_utilizations = [data[0] for data in list(self.history_buffer)[-3:]]
        if recent_utilizations[-1] > recent_utilizations[-2] > recent_utilizations[-3]:
            trend = 'increasing'
        elif recent_utilizations[-1] < recent_utilizations[-2] < recent_utilizations[-3]:
            trend = 'decreasing'
        else:
            trend = 'stable'
        
        # Calculate confidence based on data stability
        utilization_std = np.std(recent_utilizations)
        confidence = max(0.1, 1.0 - utilization_std)
        
        return {
            'confidence': confidence,
            'trend': trend,
            'recent_utilization': recent_utilizations[-1],
            'utilization_std': utilization_std
        }
    
    def predict_batch(self, network_stats_list: List[Dict]) -> List[Tuple[float, Dict]]:
        """
        Predict congestion for multiple network states
        
        Args:
            network_stats_list: List of network statistics
            
        Returns:
            List of (congestion_probability, metrics) tuples
        """
        results = []
        for stats in network_stats_list:
            prob, metrics = self.predict(stats)
            results.append((prob, metrics))
        return results
    
    def update_online(self, network_stats: Dict, actual_congestion: float) -> None:
        """
        Update model with new data (online learning)
        
        Args:
            network_stats: Network statistics
            actual_congestion: Actual congestion level observed
        """
        # Extract features
        features = self.extract_features(network_stats)
        
        # Add to history with actual congestion label
        labeled_data = np.append(features, actual_congestion)
        self.history_buffer.append(labeled_data)
        
        # Implement simple online learning for regression models
        if self.model_type != 'lstm' and len(self.history_buffer) > 50:
            # Retrain with recent data
            recent_data = np.array(list(self.history_buffer)[-50:])
            X = recent_data[:, :-1]  # Features
            y = recent_data[:, -1]   # Labels
            
            X_scaled = self.preprocess_data(X)
            self.model.fit(X_scaled, y)
            
            self.logger.info("Model updated with new data")
    
    def save_model(self, filepath: str = None) -> None:
        """Save the trained model to disk"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        if filepath is None:
            filepath = f"{MODELS_DIR}/congestion_predictor_{self.model_type}.pkl"
        
        if self.model_type == 'lstm':
            # Save TensorFlow model separately
            model_path = filepath.replace('.pkl', '_model.h5')
            self.model.save(model_path)
            
            model_data = {
                'model_path': model_path,
                'scaler': self.scaler,
                'model_type': self.model_type,
                'feature_names': self.feature_names,
                'sequence_length': self.sequence_length,
                'history_buffer': list(self.history_buffer)
            }
        else:
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'model_type': self.model_type,
                'feature_names': self.feature_names,
                'history_buffer': list(self.history_buffer)
            }
        
        joblib.dump(model_data, filepath)
        self.logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str = None) -> None:
        """Load a trained model from disk"""
        if filepath is None:
            filepath = f"{MODELS_DIR}/congestion_predictor_{self.model_type}.pkl"
        
        model_data = joblib.load(filepath)
        
        if model_data['model_type'] == 'lstm':
            # Load TensorFlow model
            self.model = keras.models.load_model(model_data['model_path'])
        else:
            self.model = model_data['model']
        
        self.scaler = model_data['scaler']
        self.model_type = model_data['model_type']
        self.feature_names = model_data['feature_names']
        self.history_buffer = deque(model_data.get('history_buffer', []), maxlen=1000)
        
        if 'sequence_length' in model_data:
            self.sequence_length = model_data['sequence_length']
        
        self.is_trained = True
        self.logger.info(f"Model loaded from {filepath}")
    
    def get_congestion_threshold(self) -> float:
        """Get the threshold for congestion classification"""
        return 0.8  # 80% utilization threshold
    
    def analyze_congestion_patterns(self) -> Dict:
        """Analyze historical congestion patterns"""
        if len(self.history_buffer) < 10:
            return {'status': 'insufficient_data'}
        
        history_array = np.array(list(self.history_buffer))
        utilizations = history_array[:, 0]  # Link utilization
        
        analysis = {
            'mean_utilization': np.mean(utilizations),
            'max_utilization': np.max(utilizations),
            'utilization_std': np.std(utilizations),
            'congestion_episodes': np.sum(utilizations > 0.8),
            'total_samples': len(utilizations),
            'congestion_rate': np.sum(utilizations > 0.8) / len(utilizations)
        }
        
        return analysis


def create_synthetic_network_data(num_samples: int = 1000, time_steps: int = 100) -> np.ndarray:
    """
    Create synthetic network data for testing
    
    Args:
        num_samples: Number of time series samples
        time_steps: Length of each time series
        
    Returns:
        Synthetic network data
    """
    np.random.seed(42)
    
    data = []
    
    for _ in range(num_samples):
        # Simulate network behavior over time
        base_utilization = np.random.uniform(0.2, 0.9)
        
        time_series = []
        current_util = base_utilization
        
        for t in range(time_steps):
            # Add some temporal correlation and noise
            trend = 0.01 * np.sin(t * 0.1) + np.random.normal(0, 0.05)
            current_util = np.clip(current_util + trend, 0.0, 1.0)
            
            # Generate correlated features
            link_utilization = current_util
            queue_length = int(link_utilization * 100 + np.random.normal(0, 10))
            packet_loss_rate = max(0, (link_utilization - 0.7) * 0.1 + np.random.normal(0, 0.01))
            bandwidth_usage = link_utilization * 1000  # Mbps
            latency = 10 + link_utilization * 50 + np.random.normal(0, 5)
            jitter = max(0, link_utilization * 10 + np.random.normal(0, 2))
            
            features = [
                link_utilization, queue_length, packet_loss_rate,
                bandwidth_usage, latency, jitter
            ]
            
            time_series.append(features)
        
        data.extend(time_series)
    
    return np.array(data)


if __name__ == "__main__":
    # Example usage and testing
    print("Creating synthetic network data...")
    network_data = create_synthetic_network_data(100, 50)
    
    # Test different models
    for model_type in ['lstm', 'regression']:
        print(f"\nTesting {model_type} model...")
        
        predictor = CongestionPredictor(model_type=model_type)
        
        try:
            metrics = predictor.train(network_data)
            print(f"Training metrics: {metrics}")
            
            # Test prediction
            test_stats = {
                'link_utilization': 0.85,
                'queue_length': 90,
                'packet_loss_rate': 0.02,
                'bandwidth_usage': 850.0,
                'latency': 45.0,
                'jitter': 8.5
            }
            
            congestion_prob, additional_metrics = predictor.predict(test_stats)
            print(f"Predicted congestion probability: {congestion_prob:.4f}")
            print(f"Additional metrics: {additional_metrics}")
            
            # Save model
            predictor.save_model()
            
        except Exception as e:
            print(f"Error with {model_type} model: {e}")
