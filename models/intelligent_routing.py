"""
Intelligent Routing using Reinforcement Learning
Implements Q-Learning and Deep Q-Network for optimal path selection
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import random
from collections import deque, defaultdict
import networkx as nx
import logging
from typing import Dict, List, Tuple, Any, Optional
import json
import joblib

from config import REINFORCEMENT_LEARNING, MODELS_DIR


class NetworkEnvironment:
    """
    Network environment for RL agent
    Simulates SDN network topology and dynamics
    """

    def __init__(self, topology: nx.Graph = None):
        # Initialize attributes first
        self.current_flows = {}
        self.link_utilizations = defaultdict(float)
        self.link_capacities = defaultdict(lambda: 1000.0)  # Mbps
        self.node_positions = {}

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Now create topology (which may reference link_capacities)
        self.topology = topology or self._create_default_topology()
        self.reset()

    def _create_default_topology(self) -> nx.Graph:
        """Create a default network topology for testing"""
        G = nx.Graph()

        # Create a mesh topology with 8 nodes
        nodes = ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"]
        G.add_nodes_from(nodes)

        # Add edges with weights (representing distance/cost)
        edges = [
            ("s1", "s2", 10),
            ("s1", "s3", 15),
            ("s1", "s4", 20),
            ("s2", "s3", 12),
            ("s2", "s5", 18),
            ("s2", "s6", 25),
            ("s3", "s4", 8),
            ("s3", "s6", 14),
            ("s3", "s7", 22),
            ("s4", "s7", 16),
            ("s4", "s8", 30),
            ("s5", "s6", 10),
            ("s5", "s8", 20),
            ("s6", "s7", 12),
            ("s6", "s8", 15),
            ("s7", "s8", 8),
        ]

        for src, dst, weight in edges:
            G.add_edge(src, dst, weight=weight)
            # Set link capacities
            self.link_capacities[(src, dst)] = random.uniform(500, 1500)
            self.link_capacities[(dst, src)] = self.link_capacities[(src, dst)]

        return G

    def reset(self) -> Dict:
        """Reset environment to initial state"""
        self.current_flows = {}
        self.link_utilizations = defaultdict(float)
        return self.get_state()

    def get_state(self) -> Dict:
        """Get current network state"""
        return {
            "topology": self.topology,
            "link_utilizations": dict(self.link_utilizations),
            "link_capacities": dict(self.link_capacities),
            "active_flows": len(self.current_flows),
        }

    def get_all_paths(self, source: str, destination: str) -> List[List[str]]:
        """Get all possible paths between source and destination"""
        try:
            paths = list(
                nx.all_simple_paths(self.topology, source, destination, cutoff=6)
            )
            return sorted(paths, key=len)[:5]  # Return top 5 shortest paths
        except nx.NetworkXNoPath:
            return []

    def calculate_path_metrics(self, path: List[str], flow_demand: float) -> Dict:
        """Calculate metrics for a given path"""
        if len(path) < 2:
            return {
                "latency": float("inf"),
                "utilization": 1.0,
                "available_bandwidth": 0,
            }

        total_latency = 0
        min_available_bandwidth = float("inf")
        max_utilization = 0

        for i in range(len(path) - 1):
            link = (path[i], path[i + 1])
            reverse_link = (path[i + 1], path[i])

            # Use the link that exists in topology
            if self.topology.has_edge(*link):
                edge_data = self.topology[link[0]][link[1]]
                current_link = link
            else:
                edge_data = self.topology[reverse_link[0]][reverse_link[1]]
                current_link = reverse_link

            # Calculate metrics
            weight = edge_data.get("weight", 10)
            capacity = self.link_capacities[current_link]
            current_utilization = self.link_utilizations[current_link]
            available_bandwidth = capacity * (1 - current_utilization)

            total_latency += weight
            min_available_bandwidth = min(min_available_bandwidth, available_bandwidth)
            max_utilization = max(max_utilization, current_utilization)

        return {
            "latency": total_latency,
            "utilization": max_utilization,
            "available_bandwidth": min_available_bandwidth,
            "path_length": len(path) - 1,
            "can_accommodate": min_available_bandwidth >= flow_demand,
        }

    def apply_flow(self, path: List[str], flow_demand: float, flow_id: str) -> bool:
        """Apply a flow to the network and update link utilizations"""
        if len(path) < 2:
            return False

        # Check if path can accommodate the flow
        metrics = self.calculate_path_metrics(path, flow_demand)
        if not metrics["can_accommodate"]:
            return False

        # Update link utilizations
        for i in range(len(path) - 1):
            link = (path[i], path[i + 1])
            reverse_link = (path[i + 1], path[i])

            current_link = link if self.topology.has_edge(*link) else reverse_link
            capacity = self.link_capacities[current_link]

            self.link_utilizations[current_link] += flow_demand / capacity

        # Store flow information
        self.current_flows[flow_id] = {
            "path": path,
            "demand": flow_demand,
            "metrics": metrics,
        }

        return True

    def remove_flow(self, flow_id: str) -> bool:
        """Remove a flow from the network"""
        if flow_id not in self.current_flows:
            return False

        flow = self.current_flows[flow_id]
        path = flow["path"]
        flow_demand = flow["demand"]

        # Update link utilizations
        for i in range(len(path) - 1):
            link = (path[i], path[i + 1])
            reverse_link = (path[i + 1], path[i])

            current_link = link if self.topology.has_edge(*link) else reverse_link
            capacity = self.link_capacities[current_link]

            self.link_utilizations[current_link] -= flow_demand / capacity
            self.link_utilizations[current_link] = max(
                0, self.link_utilizations[current_link]
            )

        del self.current_flows[flow_id]
        return True


class DQNAgent:
    """
    Deep Q-Network agent for intelligent routing
    """

    def __init__(self, state_size: int, action_size: int):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(
            maxlen=REINFORCEMENT_LEARNING["model_params"]["dqn"]["memory_size"]
        )
        self.epsilon = REINFORCEMENT_LEARNING["model_params"]["dqn"]["epsilon"]
        self.epsilon_min = REINFORCEMENT_LEARNING["model_params"]["dqn"]["epsilon_min"]
        self.epsilon_decay = REINFORCEMENT_LEARNING["model_params"]["dqn"][
            "epsilon_decay"
        ]
        self.learning_rate = REINFORCEMENT_LEARNING["model_params"]["dqn"][
            "learning_rate"
        ]
        self.batch_size = REINFORCEMENT_LEARNING["model_params"]["dqn"]["batch_size"]
        self.target_update_freq = REINFORCEMENT_LEARNING["model_params"]["dqn"][
            "target_update_freq"
        ]

        self.q_network = self._build_model()
        self.target_network = self._build_model()
        self.update_target_network()

        self.training_step = 0

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def _build_model(self) -> keras.Model:
        """Build the neural network model"""
        model = keras.Sequential(
            [
                layers.Dense(128, activation="relu", input_shape=(self.state_size,)),
                layers.Dropout(0.2),
                layers.Dense(64, activation="relu"),
                layers.Dropout(0.2),
                layers.Dense(32, activation="relu"),
                layers.Dense(self.action_size, activation="linear"),
            ]
        )

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="mse",
        )
        return model

    def update_target_network(self):
        """Update target network with current network weights"""
        self.target_network.set_weights(self.q_network.get_weights())

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Store experience in replay memory"""
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state: np.ndarray) -> int:
        """Choose action using epsilon-greedy policy"""
        if np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)

        q_values = self.q_network.predict(state.reshape(1, -1), verbose=0)
        return np.argmax(q_values[0])

    def replay(self):
        """Train the model on a batch of experiences"""
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)
        states = np.array([e[0] for e in batch])
        actions = np.array([e[1] for e in batch])
        rewards = np.array([e[2] for e in batch])
        next_states = np.array([e[3] for e in batch])
        dones = np.array([e[4] for e in batch])

        # Current Q values
        current_q_values = self.q_network.predict(states, verbose=0)

        # Next Q values from target network
        next_q_values = self.target_network.predict(next_states, verbose=0)

        # Update Q values
        for i in range(self.batch_size):
            if dones[i]:
                current_q_values[i][actions[i]] = rewards[i]
            else:
                current_q_values[i][actions[i]] = rewards[i] + 0.95 * np.max(
                    next_q_values[i]
                )

        # Train the model
        self.q_network.fit(states, current_q_values, verbose=0)

        # Update epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        # Update target network periodically
        self.training_step += 1
        if self.training_step % self.target_update_freq == 0:
            self.update_target_network()


class IntelligentRouter:
    """
    Intelligent routing system using reinforcement learning
    """

    def __init__(self, topology: nx.Graph = None, algorithm: str = "dqn"):
        self.algorithm = algorithm
        self.environment = NetworkEnvironment(topology)
        self.state_features = REINFORCEMENT_LEARNING["state_features"]
        self.actions = REINFORCEMENT_LEARNING["actions"]
        self.reward_weights = REINFORCEMENT_LEARNING["reward_function"]

        # Initialize RL agent
        if algorithm == "dqn":
            state_size = len(self.state_features)
            action_size = len(self.actions)
            self.agent = DQNAgent(state_size, action_size)
        elif algorithm == "q_learning":
            self.q_table = defaultdict(lambda: defaultdict(float))
            self.learning_rate = REINFORCEMENT_LEARNING["model_params"]["q_learning"][
                "learning_rate"
            ]
            self.discount_factor = REINFORCEMENT_LEARNING["model_params"]["q_learning"][
                "discount_factor"
            ]
            self.epsilon = REINFORCEMENT_LEARNING["model_params"]["q_learning"][
                "epsilon"
            ]
            self.epsilon_decay = REINFORCEMENT_LEARNING["model_params"]["q_learning"][
                "epsilon_decay"
            ]

        self.training_history = []

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def extract_state_features(
        self, source: str, destination: str, traffic_class: str, congestion_probs: Dict
    ) -> np.ndarray:
        """Extract state features for RL agent"""
        features = []

        # Traffic class encoding
        traffic_classes = ["VoIP", "Video", "Web", "FTP", "P2P", "Other"]
        traffic_encoding = [1 if traffic_class == tc else 0 for tc in traffic_classes]
        features.extend(traffic_encoding)

        # Get all possible paths
        paths = self.environment.get_all_paths(source, destination)

        if not paths:
            # No path available
            features.extend([0] * 10)  # Placeholder features
            return np.array(features)

        # Path-specific features (use first few paths)
        for i, path in enumerate(paths[:3]):  # Consider top 3 paths
            metrics = self.environment.calculate_path_metrics(
                path, 100
            )  # Assume 100 Mbps demand

            features.append(metrics["latency"] / 100.0)  # Normalized latency
            features.append(metrics["utilization"])
            features.append(
                metrics["available_bandwidth"] / 1000.0
            )  # Normalized bandwidth
            features.append(len(path) - 1)  # Path length

            if i >= 2:  # Only consider top 3 paths
                break

        # Pad features if fewer than 3 paths
        while len(features) < len(traffic_classes) + 12:  # 6 + 4*3
            features.append(0)

        # Network-wide congestion
        avg_congestion = (
            np.mean(list(congestion_probs.values())) if congestion_probs else 0
        )
        features.append(avg_congestion)

        return np.array(features)

    def calculate_reward(
        self, path: List[str], flow_demand: float, traffic_class: str, success: bool
    ) -> float:
        """Calculate reward for the chosen action"""
        if not success:
            return -10.0  # Heavy penalty for failed routing

        metrics = self.environment.calculate_path_metrics(path, flow_demand)

        # Reward components
        latency_reward = -metrics["latency"] * self.reward_weights["latency_weight"]
        throughput_reward = (
            metrics["available_bandwidth"]
            * self.reward_weights["throughput_weight"]
            / 1000.0
        )
        utilization_penalty = (
            -metrics["utilization"] * self.reward_weights["packet_loss_weight"]
        )

        # Load balancing reward (prefer less utilized paths)
        load_balance_reward = (1 - metrics["utilization"]) * self.reward_weights[
            "load_balance_weight"
        ]

        # QoS-aware rewards based on traffic class
        qos_reward = 0
        if traffic_class == "VoIP" and metrics["latency"] < 150:
            qos_reward = 2.0
        elif traffic_class == "Video" and metrics["latency"] < 400:
            qos_reward = 1.5
        elif traffic_class in ["Web", "FTP"] and metrics["available_bandwidth"] > 100:
            qos_reward = 1.0

        total_reward = (
            latency_reward
            + throughput_reward
            + utilization_penalty
            + load_balance_reward
            + qos_reward
        )

        return total_reward

    def select_path(
        self,
        source: str,
        destination: str,
        traffic_class: str,
        congestion_probs: Dict,
        flow_demand: float = 100,
    ) -> Tuple[List[str], str]:
        """
        Select optimal path using RL agent

        Args:
            source: Source node
            destination: Destination node
            traffic_class: Type of traffic
            congestion_probs: Congestion probabilities for links
            flow_demand: Flow bandwidth demand in Mbps

        Returns:
            Selected path and routing strategy
        """
        # Get all possible paths
        paths = self.environment.get_all_paths(source, destination)

        if not paths:
            return [], "no_path"

        # Extract state features
        state = self.extract_state_features(
            source, destination, traffic_class, congestion_probs
        )

        if self.algorithm == "dqn":
            # Use DQN to select action
            action_idx = self.agent.act(state)
            strategy = self.actions[action_idx]
        else:
            # Use Q-learning
            state_key = tuple(state.round(2))  # Discretize state
            action_idx = self._select_action_q_learning(state_key)
            strategy = self.actions[action_idx]

        # Apply routing strategy
        selected_path = self._apply_routing_strategy(
            paths, strategy, congestion_probs, traffic_class
        )

        return selected_path, strategy

    def _apply_routing_strategy(
        self,
        paths: List[List[str]],
        strategy: str,
        congestion_probs: Dict,
        traffic_class: str,
    ) -> List[str]:
        """Apply the selected routing strategy"""
        if not paths:
            return []

        if strategy == "shortest_path":
            return paths[0]  # Paths are already sorted by length

        elif strategy == "least_congested":
            best_path = paths[0]
            min_congestion = float("inf")

            for path in paths:
                avg_congestion = 0
                for i in range(len(path) - 1):
                    link = (path[i], path[i + 1])
                    congestion = congestion_probs.get(link, 0.1)
                    avg_congestion += congestion
                avg_congestion /= len(path) - 1

                if avg_congestion < min_congestion:
                    min_congestion = avg_congestion
                    best_path = path

            return best_path

        elif strategy == "load_balanced":
            best_path = paths[0]
            min_utilization = float("inf")

            for path in paths:
                metrics = self.environment.calculate_path_metrics(path, 100)
                if metrics["utilization"] < min_utilization:
                    min_utilization = metrics["utilization"]
                    best_path = path

            return best_path

        elif strategy == "qos_aware":
            # QoS-aware routing based on traffic class
            if traffic_class in ["VoIP", "Video"]:
                # Prioritize low latency
                best_path = paths[0]
                min_latency = float("inf")

                for path in paths:
                    metrics = self.environment.calculate_path_metrics(path, 100)
                    if metrics["latency"] < min_latency:
                        min_latency = metrics["latency"]
                        best_path = path

                return best_path
            else:
                # Prioritize high bandwidth
                best_path = paths[0]
                max_bandwidth = 0

                for path in paths:
                    metrics = self.environment.calculate_path_metrics(path, 100)
                    if metrics["available_bandwidth"] > max_bandwidth:
                        max_bandwidth = metrics["available_bandwidth"]
                        best_path = path

                return best_path

        return paths[0]  # Default to shortest path

    def _select_action_q_learning(self, state_key: Tuple) -> int:
        """Select action using Q-learning epsilon-greedy policy"""
        if random.random() < self.epsilon:
            return random.randrange(len(self.actions))

        q_values = [
            self.q_table[state_key][action] for action in range(len(self.actions))
        ]
        return np.argmax(q_values)

    def train_episode(
        self,
        source: str,
        destination: str,
        traffic_class: str,
        congestion_probs: Dict,
        flow_demand: float = 100,
    ) -> Dict:
        """Train the RL agent for one episode"""
        # Get initial state
        state = self.extract_state_features(
            source, destination, traffic_class, congestion_probs
        )

        # Select action
        if self.algorithm == "dqn":
            action_idx = self.agent.act(state)
        else:
            state_key = tuple(state.round(2))
            action_idx = self._select_action_q_learning(state_key)

        strategy = self.actions[action_idx]

        # Apply action
        paths = self.environment.get_all_paths(source, destination)
        selected_path = self._apply_routing_strategy(
            paths, strategy, congestion_probs, traffic_class
        )

        # Apply flow and get reward
        flow_id = f"flow_{len(self.environment.current_flows)}"
        success = self.environment.apply_flow(selected_path, flow_demand, flow_id)
        reward = self.calculate_reward(
            selected_path, flow_demand, traffic_class, success
        )

        # Get next state (after applying flow)
        next_state = self.extract_state_features(
            source, destination, traffic_class, congestion_probs
        )

        # Train agent
        if self.algorithm == "dqn":
            self.agent.remember(state, action_idx, reward, next_state, True)
            self.agent.replay()
        else:
            # Q-learning update
            next_state_key = tuple(next_state.round(2))
            max_next_q = max(
                [self.q_table[next_state_key][a] for a in range(len(self.actions))]
            )

            current_q = self.q_table[state_key][action_idx]
            new_q = current_q + self.learning_rate * (
                reward + self.discount_factor * max_next_q - current_q
            )
            self.q_table[state_key][action_idx] = new_q

            # Decay epsilon
            self.epsilon *= self.epsilon_decay

        # Clean up flow
        if success:
            self.environment.remove_flow(flow_id)

        episode_info = {
            "reward": reward,
            "success": success,
            "strategy": strategy,
            "path_length": len(selected_path) - 1 if selected_path else 0,
            "epsilon": self.epsilon
            if self.algorithm == "q_learning"
            else self.agent.epsilon,
        }

        self.training_history.append(episode_info)
        return episode_info

    def train(self, num_episodes: int = 1000) -> List[Dict]:
        """Train the intelligent routing system"""
        self.logger.info(
            f"Training {self.algorithm} agent for {num_episodes} episodes..."
        )

        # Generate random training scenarios
        nodes = list(self.environment.topology.nodes())
        traffic_classes = ["VoIP", "Video", "Web", "FTP", "P2P"]

        for episode in range(num_episodes):
            # Random scenario
            source = random.choice(nodes)
            destination = random.choice([n for n in nodes if n != source])
            traffic_class = random.choice(traffic_classes)

            # Random congestion probabilities
            congestion_probs = {}
            for edge in self.environment.topology.edges():
                congestion_probs[edge] = random.uniform(0.1, 0.9)

            flow_demand = random.uniform(50, 500)  # Random demand

            episode_info = self.train_episode(
                source, destination, traffic_class, congestion_probs, flow_demand
            )

            if episode % 100 == 0:
                avg_reward = np.mean(
                    [ep["reward"] for ep in self.training_history[-100:]]
                )
                success_rate = np.mean(
                    [ep["success"] for ep in self.training_history[-100:]]
                )
                self.logger.info(
                    f"Episode {episode}: Avg Reward = {avg_reward:.2f}, Success Rate = {success_rate:.2f}"
                )

        self.logger.info("Training completed!")
        return self.training_history

    def save_model(self, filepath: str = None) -> None:
        """Save the trained model"""
        if filepath is None:
            filepath = f"{MODELS_DIR}/intelligent_router_{self.algorithm}.pkl"

        model_data = {
            "algorithm": self.algorithm,
            "training_history": self.training_history,
            "topology": self.environment.topology,
        }

        if self.algorithm == "dqn":
            # Save DQN model
            model_path = filepath.replace(".pkl", "_dqn_model.h5")
            self.agent.q_network.save(model_path)
            model_data["dqn_model_path"] = model_path
            model_data["agent_params"] = {
                "epsilon": self.agent.epsilon,
                "training_step": self.agent.training_step,
            }
        else:
            # Save Q-table
            model_data["q_table"] = dict(self.q_table)
            model_data["epsilon"] = self.epsilon

        joblib.dump(model_data, filepath)
        self.logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: str = None) -> None:
        """Load a trained model"""
        if filepath is None:
            filepath = f"{MODELS_DIR}/intelligent_router_{self.algorithm}.pkl"

        model_data = joblib.load(filepath)

        self.algorithm = model_data["algorithm"]
        self.training_history = model_data["training_history"]

        if self.algorithm == "dqn":
            # Load DQN model
            self.agent.q_network = keras.models.load_model(model_data["dqn_model_path"])
            self.agent.target_network = keras.models.load_model(
                model_data["dqn_model_path"]
            )
            self.agent.epsilon = model_data["agent_params"]["epsilon"]
            self.agent.training_step = model_data["agent_params"]["training_step"]
        else:
            # Load Q-table
            self.q_table = defaultdict(
                lambda: defaultdict(float), model_data["q_table"]
            )
            self.epsilon = model_data["epsilon"]

        self.logger.info(f"Model loaded from {filepath}")

    def get_performance_metrics(self) -> Dict:
        """Get performance metrics from training history"""
        if not self.training_history:
            return {"status": "no_training_data"}

        recent_episodes = (
            self.training_history[-100:]
            if len(self.training_history) >= 100
            else self.training_history
        )

        return {
            "total_episodes": len(self.training_history),
            "avg_reward": np.mean([ep["reward"] for ep in recent_episodes]),
            "success_rate": np.mean([ep["success"] for ep in recent_episodes]),
            "avg_path_length": np.mean(
                [ep["path_length"] for ep in recent_episodes if ep["path_length"] > 0]
            ),
            "strategy_distribution": {
                strategy: sum(1 for ep in recent_episodes if ep["strategy"] == strategy)
                / len(recent_episodes)
                for strategy in self.actions
            },
        }


if __name__ == "__main__":
    # Example usage and testing
    print("Testing Intelligent Routing System...")

    # Test with different algorithms
    for algorithm in ["dqn", "q_learning"]:
        print(f"\nTesting {algorithm} algorithm...")

        router = IntelligentRouter(algorithm=algorithm)

        # Train the system
        training_history = router.train(num_episodes=500)

        # Test routing decision
        congestion_probs = {
            ("s1", "s2"): 0.3,
            ("s1", "s3"): 0.7,
            ("s2", "s5"): 0.5,
            ("s3", "s6"): 0.2,
        }

        path, strategy = router.select_path("s1", "s6", "VoIP", congestion_probs)
        print(f"Selected path: {' -> '.join(path)}")
        print(f"Strategy: {strategy}")

        # Get performance metrics
        metrics = router.get_performance_metrics()
        print(f"Performance metrics: {metrics}")

        # Save model
        router.save_model()
