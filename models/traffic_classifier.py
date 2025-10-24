"""
Traffic Classification Model
Implements ML models to classify network traffic into different categories
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import logging
from typing import Dict, List, Tuple, Any
import tensorflow as tf
from tensorflow import keras

from config import TRAFFIC_CLASSIFICATION, MODELS_DIR


class TrafficClassifier:
    """
    Traffic Classification using Machine Learning
    Supports Random Forest, SVM, and Neural Network models
    """

    def __init__(self, model_type: str = "random_forest"):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = TRAFFIC_CLASSIFICATION["features"]
        self.traffic_classes = TRAFFIC_CLASSIFICATION["traffic_classes"]
        self.is_trained = False

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def _create_model(self) -> Any:
        """Create the specified ML model"""
        params = TRAFFIC_CLASSIFICATION["model_params"][self.model_type]

        if self.model_type == "random_forest":
            return RandomForestClassifier(**params)
        elif self.model_type == "svm":
            return SVC(**params, probability=True)
        elif self.model_type == "neural_network":
            return MLPClassifier(
                hidden_layer_sizes=tuple(params["hidden_layers"]),
                activation=params["activation"],
                max_iter=params["epochs"],
                random_state=42,
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def _create_deep_model(self, input_dim: int, num_classes: int) -> keras.Model:
        """Create a deep neural network model using TensorFlow"""
        params = TRAFFIC_CLASSIFICATION["model_params"]["neural_network"]

        model = keras.Sequential(
            [
                keras.layers.Dense(
                    params["hidden_layers"][0],
                    activation=params["activation"],
                    input_shape=(input_dim,),
                ),
                keras.layers.Dropout(params["dropout"]),
                keras.layers.Dense(
                    params["hidden_layers"][1], activation=params["activation"]
                ),
                keras.layers.Dropout(params["dropout"]),
                keras.layers.Dense(
                    params["hidden_layers"][2], activation=params["activation"]
                ),
                keras.layers.Dropout(params["dropout"]),
                keras.layers.Dense(num_classes, activation="softmax"),
            ]
        )

        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        return model

    def extract_features(self, flow_stats: Dict) -> np.ndarray:
        """
        Extract features from flow statistics

        Args:
            flow_stats: Dictionary containing flow statistics

        Returns:
            Feature vector as numpy array
        """
        features = []

        # Basic flow statistics
        features.append(flow_stats.get("packet_count", 0))
        features.append(flow_stats.get("byte_count", 0))
        features.append(flow_stats.get("duration", 0))

        # Packet size statistics
        packet_sizes = flow_stats.get("packet_sizes", [])
        if packet_sizes:
            features.append(np.mean(packet_sizes))
            features.append(np.std(packet_sizes))
        else:
            features.extend([0, 0])

        # Inter-arrival time statistics
        inter_arrival_times = flow_stats.get("inter_arrival_times", [])
        if inter_arrival_times:
            features.append(np.mean(inter_arrival_times))
            features.append(np.std(inter_arrival_times))
        else:
            features.extend([0, 0])

        # Protocol information
        features.append(flow_stats.get("protocol", 0))
        features.append(flow_stats.get("src_port", 0))
        features.append(flow_stats.get("dst_port", 0))
        features.append(flow_stats.get("tcp_flags", 0))

        return np.array(features).reshape(1, -1)

    def preprocess_data(
        self, X: np.ndarray, y: np.ndarray = None, fit_transform: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess the input data

        Args:
            X: Feature matrix
            y: Labels (optional)
            fit_transform: Whether to fit the scalers

        Returns:
            Preprocessed features and labels
        """
        if fit_transform:
            X_scaled = self.scaler.fit_transform(X)
            if y is not None:
                y_encoded = self.label_encoder.fit_transform(y)
            else:
                y_encoded = None
        else:
            X_scaled = self.scaler.transform(X)
            if y is not None:
                y_encoded = self.label_encoder.transform(y)
            else:
                y_encoded = None

        return X_scaled, y_encoded

    def train(
        self, X: np.ndarray, y: np.ndarray, validation_split: float = 0.2
    ) -> Dict:
        """
        Train the traffic classification model

        Args:
            X: Feature matrix
            y: Labels
            validation_split: Fraction of data to use for validation

        Returns:
            Training metrics
        """
        self.logger.info(f"Training {self.model_type} model...")

        # Preprocess data
        X_scaled, y_encoded = self.preprocess_data(X, y, fit_transform=True)

        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X_scaled,
            y_encoded,
            test_size=validation_split,
            random_state=42,
            stratify=y_encoded,
        )

        # Create and train model
        if self.model_type == "neural_network" and len(X_train) > 1000:
            # Use TensorFlow for large datasets
            self.model = self._create_deep_model(
                X_train.shape[1], len(self.traffic_classes)
            )

            history = self.model.fit(
                X_train,
                y_train,
                validation_data=(X_val, y_val),
                epochs=TRAFFIC_CLASSIFICATION["model_params"]["neural_network"][
                    "epochs"
                ],
                batch_size=TRAFFIC_CLASSIFICATION["model_params"]["neural_network"][
                    "batch_size"
                ],
                verbose=1,
            )

            # Evaluate
            val_loss, val_accuracy = self.model.evaluate(X_val, y_val, verbose=0)
            y_pred = np.argmax(self.model.predict(X_val), axis=1)

        else:
            # Use scikit-learn
            self.model = self._create_model()
            self.model.fit(X_train, y_train)

            # Evaluate
            y_pred = self.model.predict(X_val)
            val_accuracy = accuracy_score(y_val, y_pred)

        # Generate classification report
        report = classification_report(
            y_val, y_pred, target_names=self.traffic_classes, output_dict=True
        )

        self.is_trained = True
        self.logger.info(
            f"Model trained successfully. Validation accuracy: {val_accuracy:.4f}"
        )

        return {
            "accuracy": val_accuracy,
            "classification_report": report,
            "confusion_matrix": confusion_matrix(y_val, y_pred).tolist(),
        }

    def predict(self, flow_stats: Dict) -> Tuple[str, float]:
        """
        Predict traffic class for a single flow

        Args:
            flow_stats: Flow statistics dictionary

        Returns:
            Predicted class and confidence score
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")

        # Extract features
        features = self.extract_features(flow_stats)

        # Preprocess
        features_scaled, _ = self.preprocess_data(features)

        # Predict
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(features_scaled)[0]
            predicted_class_idx = np.argmax(probabilities)
            confidence = probabilities[predicted_class_idx]
        else:
            # For TensorFlow model
            probabilities = self.model.predict(features_scaled)[0]
            predicted_class_idx = np.argmax(probabilities)
            confidence = probabilities[predicted_class_idx]

        predicted_class = self.traffic_classes[predicted_class_idx]

        return predicted_class, float(confidence)

    def predict_batch(self, flow_stats_list: List[Dict]) -> List[Tuple[str, float]]:
        """
        Predict traffic classes for multiple flows

        Args:
            flow_stats_list: List of flow statistics dictionaries

        Returns:
            List of (predicted_class, confidence) tuples
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")

        # Extract features for all flows
        features_list = [self.extract_features(stats) for stats in flow_stats_list]
        features_batch = np.vstack(features_list)

        # Preprocess
        features_scaled, _ = self.preprocess_data(features_batch)

        # Predict
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(features_scaled)
        else:
            probabilities = self.model.predict(features_scaled)

        results = []
        for i, probs in enumerate(probabilities):
            predicted_class_idx = np.argmax(probs)
            confidence = probs[predicted_class_idx]
            predicted_class = self.traffic_classes[predicted_class_idx]
            results.append((predicted_class, float(confidence)))

        return results

    def save_model(self, filepath: str = None) -> None:
        """Save the trained model to disk"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")

        if filepath is None:
            filepath = f"{MODELS_DIR}/traffic_classifier_{self.model_type}.pkl"

        model_data = {
            "model": self.model,
            "scaler": self.scaler,
            "label_encoder": self.label_encoder,
            "model_type": self.model_type,
            "feature_names": self.feature_names,
            "traffic_classes": self.traffic_classes,
        }

        joblib.dump(model_data, filepath)
        self.logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: str = None) -> None:
        """Load a trained model from disk"""
        if filepath is None:
            filepath = f"{MODELS_DIR}/traffic_classifier_{self.model_type}.pkl"

        model_data = joblib.load(filepath)

        self.model = model_data["model"]
        self.scaler = model_data["scaler"]
        self.label_encoder = model_data["label_encoder"]
        self.model_type = model_data["model_type"]
        self.feature_names = model_data["feature_names"]
        self.traffic_classes = model_data["traffic_classes"]
        self.is_trained = True

        self.logger.info(f"Model loaded from {filepath}")

    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance (for tree-based models)"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")

        if hasattr(self.model, "feature_importances_"):
            importance = dict(zip(self.feature_names, self.model.feature_importances_))
            return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
        else:
            self.logger.warning("Feature importance not available for this model type")
            return {}


def create_synthetic_data(num_samples: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create synthetic traffic data for testing

    Args:
        num_samples: Number of samples to generate

    Returns:
        Feature matrix and labels
    """
    np.random.seed(42)

    features = []
    labels = []

    traffic_patterns = {
        "VoIP": {
            "packet_count": (50, 200),
            "byte_count": (3000, 12000),
            "duration": (10, 300),
            "packet_size_mean": (50, 100),
            "protocol": 17,  # UDP
        },
        "Video": {
            "packet_count": (500, 2000),
            "byte_count": (100000, 1000000),
            "duration": (60, 3600),
            "packet_size_mean": (800, 1400),
            "protocol": 6,  # TCP
        },
        "Web": {
            "packet_count": (10, 100),
            "byte_count": (1000, 50000),
            "duration": (1, 60),
            "packet_size_mean": (200, 800),
            "protocol": 6,  # TCP
        },
        "FTP": {
            "packet_count": (1000, 10000),
            "byte_count": (1000000, 100000000),
            "duration": (300, 7200),
            "packet_size_mean": (1200, 1500),
            "protocol": 6,  # TCP
        },
        "Attack": {
            "packet_count": (1000, 50000),
            "byte_count": (10000, 100000),
            "duration": (1, 10),
            "packet_size_mean": (20, 100),
            "protocol": 1,  # ICMP or others
        },
        "P2P": {
            "packet_count": (2000, 20000),
            "byte_count": (500000, 50000000),
            "duration": (1800, 14400),
            "packet_size_mean": (1000, 1400),
            "protocol": 6,  # TCP
        },
        "Other": {
            "packet_count": (5, 500),
            "byte_count": (500, 100000),
            "duration": (1, 300),
            "packet_size_mean": (100, 1000),
            "protocol": 6,  # TCP or UDP
        },
    }

    samples_per_class = num_samples // len(traffic_patterns)

    for traffic_class, pattern in traffic_patterns.items():
        for _ in range(samples_per_class):
            # Generate features based on traffic pattern
            packet_count = np.random.randint(*pattern["packet_count"])
            byte_count = np.random.randint(*pattern["byte_count"])
            duration = np.random.randint(*pattern["duration"])
            packet_size_mean = np.random.randint(*pattern["packet_size_mean"])
            packet_size_std = packet_size_mean * np.random.uniform(0.1, 0.5)

            # Inter-arrival times
            if traffic_class == "VoIP":
                inter_arrival_mean = 0.02  # 20ms for VoIP
            elif traffic_class == "Video":
                inter_arrival_mean = 0.033  # ~30fps
            else:
                inter_arrival_mean = np.random.uniform(0.001, 1.0)

            inter_arrival_std = inter_arrival_mean * np.random.uniform(0.1, 0.8)

            protocol = pattern["protocol"]
            src_port = np.random.randint(1024, 65535)
            dst_port = (
                np.random.randint(1, 1024)
                if traffic_class in ["Web", "FTP"]
                else np.random.randint(1024, 65535)
            )
            tcp_flags = np.random.randint(0, 255)

            feature_vector = [
                packet_count,
                byte_count,
                duration,
                packet_size_mean,
                packet_size_std,
                inter_arrival_mean,
                inter_arrival_std,
                protocol,
                src_port,
                dst_port,
                tcp_flags,
            ]

            features.append(feature_vector)
            labels.append(traffic_class)

    return np.array(features), np.array(labels)


if __name__ == "__main__":
    # Example usage and testing
    print("Creating synthetic training data...")
    X, y = create_synthetic_data(10000)

    # Test different models
    for model_type in ["random_forest", "svm"]:
        print(f"\nTesting {model_type} model...")

        classifier = TrafficClassifier(model_type=model_type)
        metrics = classifier.train(X, y)

        print(f"Accuracy: {metrics['accuracy']:.4f}")

        # Test prediction
        test_flow = {
            "packet_count": 100,
            "byte_count": 50000,
            "duration": 30,
            "packet_sizes": [800, 900, 1000, 850],
            "inter_arrival_times": [0.033, 0.032, 0.034],
            "protocol": 6,
            "src_port": 12345,
            "dst_port": 80,
            "tcp_flags": 24,
        }

        predicted_class, confidence = classifier.predict(test_flow)
        print(f"Predicted class: {predicted_class} (confidence: {confidence:.4f})")

        # Save model
        classifier.save_model()
