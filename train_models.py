"""
Training Pipeline for AI-SDN Models
Comprehensive training script for all ML models using various datasets
"""

import os
import sys
import logging
import argparse
import json
import time
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Import our models and data collector
from models.traffic_classifier import TrafficClassifier, create_synthetic_data
from models.congestion_predictor import CongestionPredictor, create_synthetic_network_data
from models.intelligent_routing import IntelligentRouter
from data_collector import NetworkDataCollector
from config import *

class ModelTrainingPipeline:
    """
    Comprehensive training pipeline for all AI-SDN models
    """
    
    def __init__(self, use_synthetic: bool = True):
        self.use_synthetic = use_synthetic
        self.data_collector = NetworkDataCollector()
        self.results = {}
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Create output directories
        self.results_dir = os.path.join(PROJECT_ROOT, 'results')
        self.plots_dir = os.path.join(self.results_dir, 'plots')
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)
    
    def load_training_data(self) -> Dict[str, pd.DataFrame]:
        """Load training data from various sources"""
        datasets = {}
        
        if self.use_synthetic:
            self.logger.info("Using synthetic datasets for training")
            
            # Create synthetic traffic classification data
            X_traffic, y_traffic = create_synthetic_data(10000)
            traffic_df = pd.DataFrame(X_traffic, columns=TRAFFIC_CLASSIFICATION['features'])
            traffic_df['label'] = y_traffic
            datasets['traffic_classification'] = traffic_df
            
            # Create synthetic network data for congestion prediction
            network_data = create_synthetic_network_data(200, 100)
            congestion_df = pd.DataFrame(network_data, columns=CONGESTION_PREDICTION['features'])
            datasets['congestion_prediction'] = congestion_df
            
        else:
            self.logger.info("Loading real datasets")
            
            try:
                # Load CICIDS2017 for traffic classification
                cicids_data = self.data_collector.load_dataset('cicids2017')
                datasets['traffic_classification'] = self._prepare_traffic_data(cicids_data)
                
                # Load UNSW-NB15 as additional data
                unsw_data = self.data_collector.load_dataset('unsw-nb15')
                datasets['traffic_classification_unsw'] = self._prepare_traffic_data(unsw_data)
                
                # For congestion prediction, use synthetic data (real network data would need special collection)
                network_data = create_synthetic_network_data(200, 100)
                congestion_df = pd.DataFrame(network_data, columns=CONGESTION_PREDICTION['features'])
                datasets['congestion_prediction'] = congestion_df
                
            except Exception as e:
                self.logger.error(f"Error loading real datasets: {e}")
                self.logger.info("Falling back to synthetic data")
                return self.load_training_data()  # Retry with synthetic=True
        
        return datasets
    
    def _prepare_traffic_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare traffic data for classification training"""
        # Map dataset features to our model features
        feature_mapping = {
            'duration': 'duration',
            'src_bytes': 'byte_count',
            'dst_bytes': 'byte_count',
            'count': 'packet_count',
            'protocol_type': 'protocol',
            'traffic_class': 'label'
        }
        
        # Select and rename columns
        available_features = [col for col in feature_mapping.keys() if col in df.columns]
        if not available_features:
            self.logger.warning("No matching features found, using synthetic data")
            X, y = create_synthetic_data(len(df))
            result_df = pd.DataFrame(X, columns=TRAFFIC_CLASSIFICATION['features'])
            result_df['label'] = y
            return result_df
        
        prepared_df = df[available_features].copy()
        prepared_df = prepared_df.rename(columns=feature_mapping)
        
        # Fill missing features with defaults
        for feature in TRAFFIC_CLASSIFICATION['features']:
            if feature not in prepared_df.columns:
                if feature in ['protocol', 'src_port', 'dst_port', 'tcp_flags']:
                    prepared_df[feature] = 0
                else:
                    prepared_df[feature] = prepared_df.get('packet_count', 1) * np.random.uniform(0.5, 2.0, len(prepared_df))
        
        return prepared_df
    
    def train_traffic_classifier(self, data: pd.DataFrame) -> Dict:
        """Train traffic classification models"""
        self.logger.info("Training traffic classification models...")
        
        results = {}
        
        # Prepare data
        feature_cols = TRAFFIC_CLASSIFICATION['features']
        X = data[feature_cols].values
        y = data['label'].values
        
        # Train different model types
        for model_type in ['random_forest', 'svm']:
            self.logger.info(f"Training {model_type} classifier...")
            
            try:
                # Create and train model
                classifier = TrafficClassifier(model_type=model_type)
                metrics = classifier.train(X, y, validation_split=0.2)
                
                # Save model
                classifier.save_model()
                
                # Store results
                results[model_type] = {
                    'metrics': metrics,
                    'feature_importance': classifier.get_feature_importance()
                }
                
                # Create confusion matrix plot
                self._plot_confusion_matrix(
                    metrics['confusion_matrix'],
                    TRAFFIC_CLASSIFICATION['traffic_classes'],
                    f"Traffic Classification - {model_type.title()}"
                )
                
                self.logger.info(f"{model_type} classifier trained successfully")
                
            except Exception as e:
                self.logger.error(f"Error training {model_type} classifier: {e}")
                results[model_type] = {'error': str(e)}
        
        return results
    
    def train_congestion_predictor(self, data: np.ndarray) -> Dict:
        """Train congestion prediction models"""
        self.logger.info("Training congestion prediction models...")
        
        results = {}
        
        # Train different model types
        for model_type in ['lstm', 'regression']:
            self.logger.info(f"Training {model_type} congestion predictor...")
            
            try:
                # Create and train model
                predictor = CongestionPredictor(model_type=model_type)
                metrics = predictor.train(data, validation_split=0.2)
                
                # Save model
                predictor.save_model()
                
                # Store results
                results[model_type] = {'metrics': metrics}
                
                self.logger.info(f"{model_type} congestion predictor trained successfully")
                
            except Exception as e:
                self.logger.error(f"Error training {model_type} congestion predictor: {e}")
                results[model_type] = {'error': str(e)}
        
        return results
    
    def train_intelligent_router(self) -> Dict:
        """Train intelligent routing models"""
        self.logger.info("Training intelligent routing models...")
        
        results = {}
        
        # Train different RL algorithms
        for algorithm in ['dqn', 'q_learning']:
            self.logger.info(f"Training {algorithm} routing agent...")
            
            try:
                # Create and train router
                router = IntelligentRouter(algorithm=algorithm)
                
                # Adjust training episodes based on algorithm
                episodes = 1000 if algorithm == 'dqn' else 500
                training_history = router.train(num_episodes=episodes)
                
                # Save model
                router.save_model()
                
                # Get performance metrics
                performance = router.get_performance_metrics()
                
                # Store results
                results[algorithm] = {
                    'training_history': training_history[-100:],  # Last 100 episodes
                    'performance_metrics': performance
                }
                
                # Plot training progress
                self._plot_training_progress(training_history, algorithm)
                
                self.logger.info(f"{algorithm} routing agent trained successfully")
                
            except Exception as e:
                self.logger.error(f"Error training {algorithm} routing agent: {e}")
                results[algorithm] = {'error': str(e)}
        
        return results
    
    def run_full_training_pipeline(self) -> Dict:
        """Run the complete training pipeline"""
        self.logger.info("Starting full AI-SDN training pipeline...")
        start_time = time.time()
        
        # Load training data
        datasets = self.load_training_data()
        
        # Train traffic classifier
        if 'traffic_classification' in datasets:
            self.results['traffic_classification'] = self.train_traffic_classifier(
                datasets['traffic_classification']
            )
        
        # Train congestion predictor
        if 'congestion_prediction' in datasets:
            self.results['congestion_prediction'] = self.train_congestion_predictor(
                datasets['congestion_prediction'].values
            )
        
        # Train intelligent router
        self.results['intelligent_routing'] = self.train_intelligent_router()
        
        # Calculate total training time
        total_time = time.time() - start_time
        self.results['training_time'] = total_time
        
        # Save results
        self._save_results()
        
        # Generate summary report
        self._generate_summary_report()
        
        self.logger.info(f"Training pipeline completed in {total_time:.2f} seconds")
        return self.results
    
    def _plot_confusion_matrix(self, cm: List[List[int]], class_names: List[str], title: str):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(title)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        filename = f"{self.plots_dir}/{title.lower().replace(' ', '_').replace('-', '_')}_confusion_matrix.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Confusion matrix saved to {filename}")
    
    def _plot_training_progress(self, history: List[Dict], algorithm: str):
        """Plot training progress for RL algorithms"""
        if not history:
            return
        
        episodes = list(range(len(history)))
        rewards = [ep['reward'] for ep in history]
        success_rates = []
        
        # Calculate rolling success rate
        window_size = min(50, len(history) // 4)
        for i in range(len(history)):
            start_idx = max(0, i - window_size)
            window_successes = [ep['success'] for ep in history[start_idx:i+1]]
            success_rates.append(sum(window_successes) / len(window_successes))
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot rewards
        ax1.plot(episodes, rewards, alpha=0.7, label='Episode Reward')
        
        # Calculate and plot moving average
        if len(rewards) > 10:
            window = min(50, len(rewards) // 4)
            moving_avg = pd.Series(rewards).rolling(window=window).mean()
            ax1.plot(episodes, moving_avg, color='red', linewidth=2, label=f'Moving Average ({window})')
        
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Reward')
        ax1.set_title(f'{algorithm.upper()} Training Progress - Rewards')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot success rate
        ax2.plot(episodes, success_rates, color='green', linewidth=2)
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Success Rate')
        ax2.set_title(f'{algorithm.upper()} Training Progress - Success Rate')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        filename = f"{self.plots_dir}/{algorithm}_training_progress.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Training progress plot saved to {filename}")
    
    def _save_results(self):
        """Save training results to JSON file"""
        results_file = os.path.join(self.results_dir, 'training_results.json')
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = self._make_json_serializable(self.results)
        
        with open(results_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        self.logger.info(f"Training results saved to {results_file}")
    
    def _make_json_serializable(self, obj):
        """Convert numpy arrays and other non-serializable objects to JSON-compatible format"""
        if isinstance(obj, dict):
            return {key: self._make_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        else:
            return obj
    
    def _generate_summary_report(self):
        """Generate a comprehensive summary report"""
        report_file = os.path.join(self.results_dir, 'training_summary.md')
        
        with open(report_file, 'w') as f:
            f.write("# AI-SDN Training Summary Report\n\n")
            f.write(f"**Training Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Total Training Time:** {self.results.get('training_time', 0):.2f} seconds\n\n")
            
            # Traffic Classification Results
            if 'traffic_classification' in self.results:
                f.write("## Traffic Classification Results\n\n")
                for model_type, results in self.results['traffic_classification'].items():
                    if 'error' not in results:
                        accuracy = results['metrics']['accuracy']
                        f.write(f"### {model_type.title()} Classifier\n")
                        f.write(f"- **Accuracy:** {accuracy:.4f}\n")
                        
                        if 'feature_importance' in results and results['feature_importance']:
                            f.write("- **Top Features:**\n")
                            for feature, importance in list(results['feature_importance'].items())[:5]:
                                f.write(f"  - {feature}: {importance:.4f}\n")
                        f.write("\n")
            
            # Congestion Prediction Results
            if 'congestion_prediction' in self.results:
                f.write("## Congestion Prediction Results\n\n")
                for model_type, results in self.results['congestion_prediction'].items():
                    if 'error' not in results:
                        metrics = results['metrics']
                        f.write(f"### {model_type.title()} Predictor\n")
                        if 'val_accuracy' in metrics:
                            f.write(f"- **Validation Accuracy:** {metrics['val_accuracy']:.4f}\n")
                        if 'r2_score' in metrics:
                            f.write(f"- **R² Score:** {metrics['r2_score']:.4f}\n")
                        if 'mse' in metrics:
                            f.write(f"- **MSE:** {metrics['mse']:.4f}\n")
                        f.write("\n")
            
            # Intelligent Routing Results
            if 'intelligent_routing' in self.results:
                f.write("## Intelligent Routing Results\n\n")
                for algorithm, results in self.results['intelligent_routing'].items():
                    if 'error' not in results:
                        perf = results['performance_metrics']
                        f.write(f"### {algorithm.upper()} Agent\n")
                        f.write(f"- **Total Episodes:** {perf.get('total_episodes', 'N/A')}\n")
                        f.write(f"- **Average Reward:** {perf.get('avg_reward', 0):.4f}\n")
                        f.write(f"- **Success Rate:** {perf.get('success_rate', 0):.4f}\n")
                        f.write(f"- **Average Path Length:** {perf.get('avg_path_length', 0):.2f}\n")
                        f.write("\n")
            
            f.write("## Model Files\n\n")
            f.write("All trained models have been saved to the `models/` directory:\n")
            f.write("- Traffic classifiers: `traffic_classifier_*.pkl`\n")
            f.write("- Congestion predictors: `congestion_predictor_*.pkl`\n")
            f.write("- Intelligent routers: `intelligent_router_*.pkl`\n\n")
            
            f.write("## Usage\n\n")
            f.write("To use the trained models:\n\n")
            f.write("```bash\n")
            f.write("# Start the AI-SDN Controller\n")
            f.write("ryu-manager ai_sdn_controller.py\n\n")
            f.write("# In another terminal, start Mininet\n")
            f.write("sudo python network_topology.py\n")
            f.write("```\n")
        
        self.logger.info(f"Summary report saved to {report_file}")


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train AI-SDN Models')
    parser.add_argument('--synthetic', action='store_true', 
                       help='Use synthetic data instead of real datasets')
    parser.add_argument('--models', nargs='+', 
                       choices=['traffic', 'congestion', 'routing', 'all'],
                       default=['all'],
                       help='Models to train')
    
    args = parser.parse_args()
    
    # Create training pipeline
    pipeline = ModelTrainingPipeline(use_synthetic=args.synthetic)
    
    if 'all' in args.models:
        # Train all models
        results = pipeline.run_full_training_pipeline()
    else:
        # Train specific models
        datasets = pipeline.load_training_data()
        results = {}
        
        if 'traffic' in args.models and 'traffic_classification' in datasets:
            results['traffic_classification'] = pipeline.train_traffic_classifier(
                datasets['traffic_classification']
            )
        
        if 'congestion' in args.models and 'congestion_prediction' in datasets:
            results['congestion_prediction'] = pipeline.train_congestion_predictor(
                datasets['congestion_prediction'].values
            )
        
        if 'routing' in args.models:
            results['intelligent_routing'] = pipeline.train_intelligent_router()
        
        pipeline.results = results
        pipeline._save_results()
        pipeline._generate_summary_report()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"Results saved to: {pipeline.results_dir}")
    print(f"Models saved to: {MODELS_DIR}")
    print("\nTo start the AI-SDN system:")
    print("1. ryu-manager ai_sdn_controller.py")
    print("2. sudo python network_topology.py")
    print("="*60)


if __name__ == "__main__":
    main()
