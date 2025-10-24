"""
Data Collection and Feature Extraction Module
Collects network data from various sources and extracts features for ML models
"""

import pandas as pd
import numpy as np
import json
import csv
import time
import logging
from typing import Dict, List, Tuple, Any, Optional
from collections import defaultdict, deque
import threading
import requests
from scapy.all import sniff, IP, TCP, UDP, ICMP
import joblib
from datetime import datetime, timedelta

from config import DATASET_CONFIG, DATA_DIR, NETWORK_CONFIG

class NetworkDataCollector:
    """
    Collects network data from multiple sources for ML training and real-time inference
    """
    
    def __init__(self):
        self.flow_data = defaultdict(dict)
        self.packet_buffer = deque(maxlen=10000)
        self.link_stats = defaultdict(dict)
        self.collection_active = False
        self.collection_thread = None
        
        # Feature extraction parameters
        self.flow_timeout = 60  # seconds
        self.feature_window = 30  # seconds
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def start_collection(self, interface: str = 'any', duration: Optional[int] = None):
        """
        Start network data collection
        
        Args:
            interface: Network interface to capture from
            duration: Collection duration in seconds (None for continuous)
        """
        if self.collection_active:
            self.logger.warning("Data collection already active")
            return
        
        self.collection_active = True
        self.logger.info(f"Starting data collection on interface {interface}")
        
        # Start packet capture in separate thread
        self.collection_thread = threading.Thread(
            target=self._capture_packets,
            args=(interface, duration)
        )
        self.collection_thread.daemon = True
        self.collection_thread.start()
        
        # Start flow processing thread
        processing_thread = threading.Thread(target=self._process_flows)
        processing_thread.daemon = True
        processing_thread.start()
    
    def stop_collection(self):
        """Stop network data collection"""
        self.collection_active = False
        if self.collection_thread:
            self.collection_thread.join(timeout=5)
        self.logger.info("Data collection stopped")
    
    def _capture_packets(self, interface: str, duration: Optional[int]):
        """Capture packets using Scapy"""
        try:
            if duration:
                sniff(
                    iface=interface,
                    prn=self._process_packet,
                    timeout=duration,
                    store=False
                )
            else:
                sniff(
                    iface=interface,
                    prn=self._process_packet,
                    stop_filter=lambda x: not self.collection_active,
                    store=False
                )
        except Exception as e:
            self.logger.error(f"Error in packet capture: {e}")
    
    def _process_packet(self, packet):
        """Process individual packet"""
        try:
            if IP in packet:
                packet_info = self._extract_packet_features(packet)
                self.packet_buffer.append(packet_info)
        except Exception as e:
            self.logger.debug(f"Error processing packet: {e}")
    
    def _extract_packet_features(self, packet) -> Dict:
        """Extract features from a single packet"""
        features = {
            'timestamp': time.time(),
            'packet_size': len(packet),
        }
        
        if IP in packet:
            ip_layer = packet[IP]
            features.update({
                'src_ip': ip_layer.src,
                'dst_ip': ip_layer.dst,
                'protocol': ip_layer.proto,
                'ttl': ip_layer.ttl,
                'ip_len': ip_layer.len
            })
            
            # Transport layer features
            if TCP in packet:
                tcp_layer = packet[TCP]
                features.update({
                    'src_port': tcp_layer.sport,
                    'dst_port': tcp_layer.dport,
                    'tcp_flags': tcp_layer.flags,
                    'tcp_window': tcp_layer.window,
                    'tcp_seq': tcp_layer.seq,
                    'tcp_ack': tcp_layer.ack
                })
            elif UDP in packet:
                udp_layer = packet[UDP]
                features.update({
                    'src_port': udp_layer.sport,
                    'dst_port': udp_layer.dport,
                    'tcp_flags': 0,
                    'tcp_window': 0,
                    'tcp_seq': 0,
                    'tcp_ack': 0
                })
            elif ICMP in packet:
                icmp_layer = packet[ICMP]
                features.update({
                    'src_port': 0,
                    'dst_port': 0,
                    'tcp_flags': 0,
                    'tcp_window': 0,
                    'tcp_seq': 0,
                    'tcp_ack': 0,
                    'icmp_type': icmp_layer.type,
                    'icmp_code': icmp_layer.code
                })
        
        return features
    
    def _process_flows(self):
        """Process packets into flows"""
        while self.collection_active:
            try:
                current_time = time.time()
                
                # Process packets in buffer
                while self.packet_buffer:
                    packet_info = self.packet_buffer.popleft()
                    flow_key = self._get_flow_key(packet_info)
                    
                    if flow_key not in self.flow_data:
                        self.flow_data[flow_key] = self._initialize_flow(packet_info)
                    
                    self._update_flow(self.flow_data[flow_key], packet_info)
                
                # Clean up expired flows
                self._cleanup_expired_flows(current_time)
                
                time.sleep(1)  # Process every second
                
            except Exception as e:
                self.logger.error(f"Error in flow processing: {e}")
    
    def _get_flow_key(self, packet_info: Dict) -> str:
        """Generate flow key from packet information"""
        src_ip = packet_info.get('src_ip', '0.0.0.0')
        dst_ip = packet_info.get('dst_ip', '0.0.0.0')
        src_port = packet_info.get('src_port', 0)
        dst_port = packet_info.get('dst_port', 0)
        protocol = packet_info.get('protocol', 0)
        
        # Create bidirectional flow key
        if src_ip < dst_ip or (src_ip == dst_ip and src_port < dst_port):
            return f"{src_ip}:{src_port}-{dst_ip}:{dst_port}-{protocol}"
        else:
            return f"{dst_ip}:{dst_port}-{src_ip}:{src_port}-{protocol}"
    
    def _initialize_flow(self, packet_info: Dict) -> Dict:
        """Initialize a new flow"""
        return {
            'start_time': packet_info['timestamp'],
            'last_seen': packet_info['timestamp'],
            'packet_count': 0,
            'byte_count': 0,
            'packet_sizes': [],
            'inter_arrival_times': [],
            'tcp_flags_or': 0,
            'tcp_flags_and': 0xFF,
            'src_ip': packet_info.get('src_ip'),
            'dst_ip': packet_info.get('dst_ip'),
            'src_port': packet_info.get('src_port', 0),
            'dst_port': packet_info.get('dst_port', 0),
            'protocol': packet_info.get('protocol', 0),
            'forward_packets': 0,
            'backward_packets': 0,
            'forward_bytes': 0,
            'backward_bytes': 0
        }
    
    def _update_flow(self, flow: Dict, packet_info: Dict):
        """Update flow with new packet information"""
        current_time = packet_info['timestamp']
        packet_size = packet_info['packet_size']
        
        # Update basic statistics
        flow['packet_count'] += 1
        flow['byte_count'] += packet_size
        flow['packet_sizes'].append(packet_size)
        
        # Calculate inter-arrival time
        if flow['last_seen'] != flow['start_time']:
            inter_arrival = current_time - flow['last_seen']
            flow['inter_arrival_times'].append(inter_arrival)
        
        flow['last_seen'] = current_time
        
        # Update TCP flags
        tcp_flags = packet_info.get('tcp_flags', 0)
        flow['tcp_flags_or'] |= tcp_flags
        flow['tcp_flags_and'] &= tcp_flags
        
        # Determine packet direction
        if (packet_info.get('src_ip') == flow['src_ip'] and 
            packet_info.get('src_port') == flow['src_port']):
            flow['forward_packets'] += 1
            flow['forward_bytes'] += packet_size
        else:
            flow['backward_packets'] += 1
            flow['backward_bytes'] += packet_size
    
    def _cleanup_expired_flows(self, current_time: float):
        """Remove expired flows"""
        expired_flows = []
        
        for flow_key, flow in self.flow_data.items():
            if current_time - flow['last_seen'] > self.flow_timeout:
                expired_flows.append(flow_key)
        
        for flow_key in expired_flows:
            del self.flow_data[flow_key]
    
    def extract_flow_features(self, flow: Dict) -> Dict:
        """Extract ML features from flow data"""
        duration = flow['last_seen'] - flow['start_time']
        packet_sizes = flow['packet_sizes']
        inter_arrivals = flow['inter_arrival_times']
        
        features = {
            # Basic flow features
            'duration': duration,
            'packet_count': flow['packet_count'],
            'byte_count': flow['byte_count'],
            'packets_per_second': flow['packet_count'] / max(duration, 0.001),
            'bytes_per_second': flow['byte_count'] / max(duration, 0.001),
            
            # Packet size statistics
            'packet_size_mean': np.mean(packet_sizes) if packet_sizes else 0,
            'packet_size_std': np.std(packet_sizes) if len(packet_sizes) > 1 else 0,
            'packet_size_min': np.min(packet_sizes) if packet_sizes else 0,
            'packet_size_max': np.max(packet_sizes) if packet_sizes else 0,
            
            # Inter-arrival time statistics
            'inter_arrival_mean': np.mean(inter_arrivals) if inter_arrivals else 0,
            'inter_arrival_std': np.std(inter_arrivals) if len(inter_arrivals) > 1 else 0,
            'inter_arrival_min': np.min(inter_arrivals) if inter_arrivals else 0,
            'inter_arrival_max': np.max(inter_arrivals) if inter_arrivals else 0,
            
            # Protocol information
            'protocol': flow['protocol'],
            'src_port': flow['src_port'],
            'dst_port': flow['dst_port'],
            
            # TCP flags
            'tcp_flags_or': flow['tcp_flags_or'],
            'tcp_flags_and': flow['tcp_flags_and'],
            
            # Bidirectional flow features
            'forward_packets': flow['forward_packets'],
            'backward_packets': flow['backward_packets'],
            'forward_bytes': flow['forward_bytes'],
            'backward_bytes': flow['backward_bytes'],
            'flow_asymmetry': abs(flow['forward_packets'] - flow['backward_packets']) / max(flow['packet_count'], 1)
        }
        
        return features
    
    def get_current_flows(self) -> List[Dict]:
        """Get current active flows with extracted features"""
        flows = []
        for flow_key, flow_data in self.flow_data.items():
            features = self.extract_flow_features(flow_data)
            features['flow_key'] = flow_key
            flows.append(features)
        return flows
    
    def save_flows_to_csv(self, filepath: str):
        """Save current flows to CSV file"""
        flows = self.get_current_flows()
        if not flows:
            self.logger.warning("No flows to save")
            return
        
        df = pd.DataFrame(flows)
        df.to_csv(filepath, index=False)
        self.logger.info(f"Saved {len(flows)} flows to {filepath}")
    
    def load_dataset(self, dataset_name: str) -> pd.DataFrame:
        """
        Load and preprocess datasets (CICIDS2017, UNSW-NB15, etc.)
        
        Args:
            dataset_name: Name of the dataset to load
            
        Returns:
            Preprocessed dataset as DataFrame
        """
        if dataset_name.lower() == 'cicids2017':
            return self._load_cicids2017()
        elif dataset_name.lower() == 'unsw-nb15':
            return self._load_unsw_nb15()
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
    
    def _load_cicids2017(self) -> pd.DataFrame:
        """Load and preprocess CICIDS2017 dataset"""
        dataset_path = DATASET_CONFIG['cicids2017_path']
        
        try:
            # CICIDS2017 typically comes as multiple CSV files
            csv_files = []
            import os
            if os.path.exists(dataset_path):
                for file in os.listdir(dataset_path):
                    if file.endswith('.csv'):
                        csv_files.append(os.path.join(dataset_path, file))
            
            if not csv_files:
                self.logger.warning("No CICIDS2017 CSV files found, creating synthetic data")
                return self._create_synthetic_cicids_data()
            
            # Load and combine all CSV files
            dataframes = []
            for csv_file in csv_files:
                df = pd.read_csv(csv_file)
                dataframes.append(df)
            
            combined_df = pd.concat(dataframes, ignore_index=True)
            
            # Preprocess the dataset
            processed_df = self._preprocess_cicids2017(combined_df)
            
            self.logger.info(f"Loaded CICIDS2017 dataset with {len(processed_df)} samples")
            return processed_df
            
        except Exception as e:
            self.logger.error(f"Error loading CICIDS2017: {e}")
            return self._create_synthetic_cicids_data()
    
    def _preprocess_cicids2017(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess CICIDS2017 dataset"""
        # Handle missing values
        df = df.fillna(0)
        
        # Remove infinite values
        df = df.replace([np.inf, -np.inf], 0)
        
        # Standardize column names
        df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
        
        # Map labels to standard traffic classes
        label_mapping = {
            'benign': 'Web',
            'dos': 'Attack',
            'ddos': 'Attack',
            'portscan': 'Attack',
            'bot': 'Attack',
            'infiltration': 'Attack',
            'web_attack': 'Attack',
            'brute_force': 'Attack'
        }
        
        if 'label' in df.columns:
            df['traffic_class'] = df['label'].str.lower().map(label_mapping).fillna('Other')
        
        return df
    
    def _load_unsw_nb15(self) -> pd.DataFrame:
        """Load and preprocess UNSW-NB15 dataset"""
        dataset_path = DATASET_CONFIG['unsw_nb15_path']
        
        try:
            # UNSW-NB15 structure
            train_file = f"{dataset_path}/UNSW_NB15_training-set.csv"
            test_file = f"{dataset_path}/UNSW_NB15_testing-set.csv"
            
            import os
            if not (os.path.exists(train_file) and os.path.exists(test_file)):
                self.logger.warning("UNSW-NB15 files not found, creating synthetic data")
                return self._create_synthetic_unsw_data()
            
            # Load training and testing sets
            train_df = pd.read_csv(train_file)
            test_df = pd.read_csv(test_file)
            
            # Combine datasets
            combined_df = pd.concat([train_df, test_df], ignore_index=True)
            
            # Preprocess
            processed_df = self._preprocess_unsw_nb15(combined_df)
            
            self.logger.info(f"Loaded UNSW-NB15 dataset with {len(processed_df)} samples")
            return processed_df
            
        except Exception as e:
            self.logger.error(f"Error loading UNSW-NB15: {e}")
            return self._create_synthetic_unsw_data()
    
    def _preprocess_unsw_nb15(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess UNSW-NB15 dataset"""
        # Handle missing values
        df = df.fillna(0)
        
        # Remove infinite values
        df = df.replace([np.inf, -np.inf], 0)
        
        # Map attack categories to traffic classes
        attack_mapping = {
            'normal': 'Web',
            'generic': 'Attack',
            'exploits': 'Attack',
            'fuzzers': 'Attack',
            'dos': 'Attack',
            'reconnaissance': 'Attack',
            'analysis': 'Attack',
            'backdoor': 'Attack',
            'shellcode': 'Attack',
            'worms': 'Attack'
        }
        
        if 'attack_cat' in df.columns:
            df['traffic_class'] = df['attack_cat'].str.lower().map(attack_mapping).fillna('Other')
        
        return df
    
    def _create_synthetic_cicids_data(self) -> pd.DataFrame:
        """Create synthetic data in CICIDS2017 format"""
        self.logger.info("Creating synthetic CICIDS2017-style data")
        
        np.random.seed(42)
        n_samples = 10000
        
        data = {
            'duration': np.random.exponential(30, n_samples),
            'protocol_type': np.random.choice(['tcp', 'udp', 'icmp'], n_samples, p=[0.7, 0.25, 0.05]),
            'src_bytes': np.random.lognormal(8, 2, n_samples),
            'dst_bytes': np.random.lognormal(7, 2, n_samples),
            'count': np.random.poisson(5, n_samples),
            'srv_count': np.random.poisson(3, n_samples),
            'traffic_class': np.random.choice(['Web', 'FTP', 'Video', 'VoIP', 'Attack'], 
                                            n_samples, p=[0.4, 0.2, 0.2, 0.1, 0.1])
        }
        
        return pd.DataFrame(data)
    
    def _create_synthetic_unsw_data(self) -> pd.DataFrame:
        """Create synthetic data in UNSW-NB15 format"""
        self.logger.info("Creating synthetic UNSW-NB15-style data")
        
        np.random.seed(42)
        n_samples = 10000
        
        data = {
            'dur': np.random.exponential(20, n_samples),
            'proto': np.random.choice(['tcp', 'udp', 'icmp'], n_samples, p=[0.7, 0.25, 0.05]),
            'sbytes': np.random.lognormal(7, 1.5, n_samples),
            'dbytes': np.random.lognormal(6.5, 1.5, n_samples),
            'sttl': np.random.randint(1, 255, n_samples),
            'dttl': np.random.randint(1, 255, n_samples),
            'traffic_class': np.random.choice(['Web', 'P2P', 'Video', 'Attack'], 
                                            n_samples, p=[0.5, 0.2, 0.2, 0.1])
        }
        
        return pd.DataFrame(data)


class RealTimeFeatureExtractor:
    """
    Real-time feature extraction for live network monitoring
    """
    
    def __init__(self, window_size: int = 30):
        self.window_size = window_size  # seconds
        self.flow_windows = defaultdict(lambda: deque(maxlen=1000))
        self.link_windows = defaultdict(lambda: deque(maxlen=1000))
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def add_flow_sample(self, flow_id: str, features: Dict):
        """Add a flow sample to the time window"""
        features['timestamp'] = time.time()
        self.flow_windows[flow_id].append(features)
    
    def add_link_sample(self, link_id: str, stats: Dict):
        """Add a link statistics sample to the time window"""
        stats['timestamp'] = time.time()
        self.link_windows[link_id].append(stats)
    
    def get_flow_features(self, flow_id: str) -> Dict:
        """Extract aggregated features for a flow over the time window"""
        if flow_id not in self.flow_windows:
            return {}
        
        samples = list(self.flow_windows[flow_id])
        if not samples:
            return {}
        
        # Filter samples within time window
        current_time = time.time()
        recent_samples = [s for s in samples 
                         if current_time - s['timestamp'] <= self.window_size]
        
        if not recent_samples:
            return {}
        
        # Extract aggregated features
        features = {
            'sample_count': len(recent_samples),
            'time_span': current_time - recent_samples[0]['timestamp'],
        }
        
        # Aggregate numerical features
        numerical_features = ['packet_count', 'byte_count', 'duration', 'packets_per_second']
        for feature in numerical_features:
            values = [s.get(feature, 0) for s in recent_samples]
            if values:
                features[f'{feature}_mean'] = np.mean(values)
                features[f'{feature}_std'] = np.std(values)
                features[f'{feature}_min'] = np.min(values)
                features[f'{feature}_max'] = np.max(values)
        
        return features
    
    def get_link_features(self, link_id: str) -> Dict:
        """Extract aggregated features for a link over the time window"""
        if link_id not in self.link_windows:
            return {}
        
        samples = list(self.link_windows[link_id])
        if not samples:
            return {}
        
        # Filter samples within time window
        current_time = time.time()
        recent_samples = [s for s in samples 
                         if current_time - s['timestamp'] <= self.window_size]
        
        if not recent_samples:
            return {}
        
        # Extract aggregated features
        features = {
            'sample_count': len(recent_samples),
            'time_span': current_time - recent_samples[0]['timestamp'],
        }
        
        # Aggregate link statistics
        link_features = ['link_utilization', 'queue_length', 'packet_loss_rate', 
                        'bandwidth_usage', 'latency', 'jitter']
        for feature in link_features:
            values = [s.get(feature, 0) for s in recent_samples]
            if values:
                features[f'{feature}_mean'] = np.mean(values)
                features[f'{feature}_std'] = np.std(values)
                features[f'{feature}_trend'] = self._calculate_trend(values)
        
        return features
    
    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend direction for a series of values"""
        if len(values) < 3:
            return 'stable'
        
        # Simple trend calculation
        first_half = np.mean(values[:len(values)//2])
        second_half = np.mean(values[len(values)//2:])
        
        if second_half > first_half * 1.1:
            return 'increasing'
        elif second_half < first_half * 0.9:
            return 'decreasing'
        else:
            return 'stable'


if __name__ == "__main__":
    # Example usage
    collector = NetworkDataCollector()
    
    # Test dataset loading
    print("Testing dataset loading...")
    
    try:
        cicids_data = collector.load_dataset('cicids2017')
        print(f"CICIDS2017 dataset shape: {cicids_data.shape}")
        print(f"Traffic classes: {cicids_data['traffic_class'].value_counts()}")
    except Exception as e:
        print(f"Error loading CICIDS2017: {e}")
    
    try:
        unsw_data = collector.load_dataset('unsw-nb15')
        print(f"UNSW-NB15 dataset shape: {unsw_data.shape}")
        print(f"Traffic classes: {unsw_data['traffic_class'].value_counts()}")
    except Exception as e:
        print(f"Error loading UNSW-NB15: {e}")
    
    # Test real-time feature extraction
    print("\nTesting real-time feature extraction...")
    extractor = RealTimeFeatureExtractor()
    
    # Simulate some flow data
    for i in range(10):
        flow_features = {
            'packet_count': np.random.randint(10, 1000),
            'byte_count': np.random.randint(1000, 100000),
            'duration': np.random.uniform(1, 60),
            'packets_per_second': np.random.uniform(1, 100)
        }
        extractor.add_flow_sample('flow_1', flow_features)
        time.sleep(0.1)
    
    aggregated_features = extractor.get_flow_features('flow_1')
    print(f"Aggregated flow features: {aggregated_features}")
