#!/usr/bin/env python3
"""
Performance Monitoring and Visualization Tools
Real-time monitoring dashboard for the AI-SDN system
"""

import os
import sys
import time
import json
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any, Optional
import logging
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import ttk
import queue

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from online_learning import OnlineLearningManager
from data_collector import NetworkDataCollector, RealTimeFeatureExtractor
from config import *

class PerformanceMonitor:
    """
    Real-time performance monitoring for AI-SDN system
    """
    
    def __init__(self):
        self.monitoring_active = False
        self.data_queue = queue.Queue()
        self.metrics_history = {
            'timestamp': [],
            'traffic_accuracy': [],
            'congestion_mae': [],
            'routing_success': [],
            'network_throughput': [],
            'average_latency': [],
            'packet_loss_rate': []
        }
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def start_monitoring(self, update_interval: int = 5):
        """Start performance monitoring"""
        self.monitoring_active = True
        self.update_interval = update_interval
        
        # Start data collection thread
        monitor_thread = threading.Thread(target=self._monitoring_loop)
        monitor_thread.daemon = True
        monitor_thread.start()
        
        self.logger.info("Performance monitoring started")
    
    def stop_monitoring(self):
        """Stop performance monitoring"""
        self.monitoring_active = False
        self.logger.info("Performance monitoring stopped")
    
    def _monitoring_loop(self):
        """Main monitoring loop"""
        while self.monitoring_active:
            try:
                # Collect current metrics
                metrics = self._collect_current_metrics()
                
                # Add to history
                self._update_metrics_history(metrics)
                
                # Put in queue for GUI updates
                self.data_queue.put(metrics)
                
                time.sleep(self.update_interval)
                
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                time.sleep(self.update_interval)
    
    def _collect_current_metrics(self) -> Dict:
        """Collect current system metrics"""
        current_time = time.time()
        
        # Simulate metrics collection (in real system, this would query actual components)
        metrics = {
            'timestamp': current_time,
            'traffic_accuracy': np.random.uniform(0.85, 0.95),
            'congestion_mae': np.random.uniform(0.05, 0.15),
            'routing_success': np.random.uniform(0.90, 0.98),
            'network_throughput': np.random.uniform(500, 1000),  # Mbps
            'average_latency': np.random.uniform(10, 50),  # ms
            'packet_loss_rate': np.random.uniform(0, 0.05),  # percentage
            'active_flows': np.random.randint(50, 200),
            'cpu_usage': np.random.uniform(20, 80),  # percentage
            'memory_usage': np.random.uniform(30, 70)  # percentage
        }
        
        return metrics
    
    def _update_metrics_history(self, metrics: Dict):
        """Update metrics history"""
        # Keep only recent history (last 100 points)
        max_history = 100
        
        for key in self.metrics_history:
            if key in metrics:
                self.metrics_history[key].append(metrics[key])
                if len(self.metrics_history[key]) > max_history:
                    self.metrics_history[key] = self.metrics_history[key][-max_history:]
    
    def get_current_metrics(self) -> Dict:
        """Get current performance metrics"""
        if not self.metrics_history['timestamp']:
            return {}
        
        latest_metrics = {}
        for key in self.metrics_history:
            if self.metrics_history[key]:
                latest_metrics[key] = self.metrics_history[key][-1]
        
        return latest_metrics
    
    def get_metrics_summary(self) -> Dict:
        """Get summary statistics of metrics"""
        summary = {}
        
        for key, values in self.metrics_history.items():
            if key != 'timestamp' and values:
                summary[key] = {
                    'current': values[-1],
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values)
                }
        
        return summary
    
    def export_metrics(self, filepath: str):
        """Export metrics to CSV file"""
        df = pd.DataFrame(self.metrics_history)
        df.to_csv(filepath, index=False)
        self.logger.info(f"Metrics exported to {filepath}")


class MonitoringGUI:
    """
    GUI for real-time monitoring dashboard
    """
    
    def __init__(self, monitor: PerformanceMonitor):
        self.monitor = monitor
        self.root = tk.Tk()
        self.root.title("AI-SDN Performance Monitor")
        self.root.geometry("1200x800")
        
        # Configure style
        style = ttk.Style()
        style.theme_use('clam')
        
        self.setup_gui()
        self.update_thread = None
        self.running = False
    
    def setup_gui(self):
        """Setup the GUI layout"""
        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_label = ttk.Label(main_frame, text="AI-SDN System Performance Monitor", 
                               font=('Arial', 16, 'bold'))
        title_label.pack(pady=(0, 10))
        
        # Create notebook for tabs
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        # Real-time metrics tab
        self.realtime_frame = ttk.Frame(notebook)
        notebook.add(self.realtime_frame, text="Real-time Metrics")
        self.setup_realtime_tab()
        
        # Historical data tab
        self.history_frame = ttk.Frame(notebook)
        notebook.add(self.history_frame, text="Historical Data")
        self.setup_history_tab()
        
        # System status tab
        self.status_frame = ttk.Frame(notebook)
        notebook.add(self.status_frame, text="System Status")
        self.setup_status_tab()
        
        # Control buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.start_button = ttk.Button(button_frame, text="Start Monitoring", 
                                      command=self.start_monitoring)
        self.start_button.pack(side=tk.LEFT, padx=(0, 5))
        
        self.stop_button = ttk.Button(button_frame, text="Stop Monitoring", 
                                     command=self.stop_monitoring, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=(0, 5))
        
        self.export_button = ttk.Button(button_frame, text="Export Data", 
                                       command=self.export_data)
        self.export_button.pack(side=tk.LEFT, padx=(0, 5))
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, 
                              relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(fill=tk.X, pady=(10, 0))
    
    def setup_realtime_tab(self):
        """Setup real-time metrics tab"""
        # Metrics display frame
        metrics_frame = ttk.LabelFrame(self.realtime_frame, text="Current Metrics")
        metrics_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Create metric labels
        self.metric_labels = {}
        metrics = [
            ('Traffic Accuracy', 'traffic_accuracy', '%'),
            ('Congestion MAE', 'congestion_mae', ''),
            ('Routing Success', 'routing_success', '%'),
            ('Network Throughput', 'network_throughput', 'Mbps'),
            ('Average Latency', 'average_latency', 'ms'),
            ('Packet Loss Rate', 'packet_loss_rate', '%')
        ]
        
        for i, (display_name, key, unit) in enumerate(metrics):
            row = i // 2
            col = i % 2
            
            label_frame = ttk.Frame(metrics_frame)
            label_frame.grid(row=row, column=col, padx=10, pady=5, sticky=tk.W)
            
            name_label = ttk.Label(label_frame, text=f"{display_name}:", font=('Arial', 10, 'bold'))
            name_label.pack(side=tk.LEFT)
            
            value_label = ttk.Label(label_frame, text="--", font=('Arial', 10))
            value_label.pack(side=tk.LEFT, padx=(5, 0))
            
            self.metric_labels[key] = (value_label, unit)
        
        # Real-time plot frame
        plot_frame = ttk.LabelFrame(self.realtime_frame, text="Real-time Plots")
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create matplotlib figure
        self.fig, self.axes = plt.subplots(2, 2, figsize=(10, 6))
        self.fig.tight_layout(pad=3.0)
        
        # Embed plot in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def setup_history_tab(self):
        """Setup historical data tab"""
        # Time range selection
        range_frame = ttk.LabelFrame(self.history_frame, text="Time Range")
        range_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Label(range_frame, text="Show last:").pack(side=tk.LEFT, padx=(10, 5))
        
        self.time_range_var = tk.StringVar(value="1 hour")
        time_range_combo = ttk.Combobox(range_frame, textvariable=self.time_range_var,
                                       values=["10 minutes", "1 hour", "6 hours", "24 hours"])
        time_range_combo.pack(side=tk.LEFT, padx=(0, 10))
        
        refresh_button = ttk.Button(range_frame, text="Refresh", 
                                   command=self.refresh_history)
        refresh_button.pack(side=tk.LEFT)
        
        # Historical plots
        history_plot_frame = ttk.LabelFrame(self.history_frame, text="Historical Trends")
        history_plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create historical plot
        self.history_fig, self.history_axes = plt.subplots(2, 2, figsize=(10, 6))
        self.history_fig.tight_layout(pad=3.0)
        
        self.history_canvas = FigureCanvasTkAgg(self.history_fig, history_plot_frame)
        self.history_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def setup_status_tab(self):
        """Setup system status tab"""
        # System info frame
        info_frame = ttk.LabelFrame(self.status_frame, text="System Information")
        info_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # System status text
        self.status_text = tk.Text(info_frame, height=10, width=80)
        scrollbar = ttk.Scrollbar(info_frame, orient=tk.VERTICAL, command=self.status_text.yview)
        self.status_text.configure(yscrollcommand=scrollbar.set)
        
        self.status_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=10)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=10)
        
        # Alert frame
        alert_frame = ttk.LabelFrame(self.status_frame, text="Alerts & Notifications")
        alert_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.alert_listbox = tk.Listbox(alert_frame)
        alert_scrollbar = ttk.Scrollbar(alert_frame, orient=tk.VERTICAL, 
                                       command=self.alert_listbox.yview)
        self.alert_listbox.configure(yscrollcommand=alert_scrollbar.set)
        
        self.alert_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=10)
        alert_scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=10)
    
    def start_monitoring(self):
        """Start monitoring"""
        self.monitor.start_monitoring()
        self.running = True
        
        # Start GUI update thread
        self.update_thread = threading.Thread(target=self.update_gui_loop)
        self.update_thread.daemon = True
        self.update_thread.start()
        
        # Update button states
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.status_var.set("Monitoring active")
    
    def stop_monitoring(self):
        """Stop monitoring"""
        self.monitor.stop_monitoring()
        self.running = False
        
        # Update button states
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.status_var.set("Monitoring stopped")
    
    def update_gui_loop(self):
        """GUI update loop"""
        while self.running:
            try:
                # Get new data from queue
                while not self.monitor.data_queue.empty():
                    metrics = self.monitor.data_queue.get_nowait()
                    self.update_displays(metrics)
                
                time.sleep(1)  # Update GUI every second
                
            except Exception as e:
                print(f"GUI update error: {e}")
    
    def update_displays(self, metrics: Dict):
        """Update all displays with new metrics"""
        # Update metric labels
        for key, (label, unit) in self.metric_labels.items():
            if key in metrics:
                value = metrics[key]
                if unit == '%':
                    display_value = f"{value*100:.1f}%"
                elif unit == 'ms':
                    display_value = f"{value:.1f} {unit}"
                elif unit == 'Mbps':
                    display_value = f"{value:.0f} {unit}"
                else:
                    display_value = f"{value:.3f}"
                
                label.config(text=display_value)
        
        # Update real-time plots
        self.update_realtime_plots()
        
        # Update status
        self.update_status_display(metrics)
    
    def update_realtime_plots(self):
        """Update real-time plots"""
        try:
            history = self.monitor.metrics_history
            
            if not history['timestamp']:
                return
            
            # Clear axes
            for ax in self.axes.flat:
                ax.clear()
            
            # Convert timestamps to relative time (seconds ago)
            current_time = time.time()
            time_ago = [(current_time - ts) for ts in history['timestamp']]
            
            # Plot 1: Accuracy metrics
            self.axes[0, 0].plot(time_ago, [x*100 for x in history['traffic_accuracy']], 
                                label='Traffic Accuracy', color='blue')
            self.axes[0, 0].plot(time_ago, [x*100 for x in history['routing_success']], 
                                label='Routing Success', color='green')
            self.axes[0, 0].set_ylabel('Accuracy (%)')
            self.axes[0, 0].set_title('Model Accuracy')
            self.axes[0, 0].legend()
            self.axes[0, 0].grid(True, alpha=0.3)
            
            # Plot 2: Network performance
            ax2 = self.axes[0, 1]
            ax2.plot(time_ago, history['network_throughput'], color='purple', label='Throughput')
            ax2.set_ylabel('Throughput (Mbps)', color='purple')
            ax2.set_title('Network Performance')
            ax2.grid(True, alpha=0.3)
            
            ax2_twin = ax2.twinx()
            ax2_twin.plot(time_ago, history['average_latency'], color='orange', label='Latency')
            ax2_twin.set_ylabel('Latency (ms)', color='orange')
            
            # Plot 3: Error metrics
            self.axes[1, 0].plot(time_ago, history['congestion_mae'], color='red')
            self.axes[1, 0].set_ylabel('MAE')
            self.axes[1, 0].set_xlabel('Time (seconds ago)')
            self.axes[1, 0].set_title('Congestion Prediction Error')
            self.axes[1, 0].grid(True, alpha=0.3)
            
            # Plot 4: Packet loss
            self.axes[1, 1].plot(time_ago, [x*100 for x in history['packet_loss_rate']], 
                                color='brown')
            self.axes[1, 1].set_ylabel('Loss Rate (%)')
            self.axes[1, 1].set_xlabel('Time (seconds ago)')
            self.axes[1, 1].set_title('Packet Loss Rate')
            self.axes[1, 1].grid(True, alpha=0.3)
            
            # Invert x-axis so recent data is on the right
            for ax in self.axes.flat:
                ax.invert_xaxis()
            
            self.canvas.draw()
            
        except Exception as e:
            print(f"Plot update error: {e}")
    
    def update_status_display(self, metrics: Dict):
        """Update system status display"""
        try:
            # Update status text
            status_info = f"""System Status - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

AI Models:
- Traffic Classifier: Active
- Congestion Predictor: Active  
- Intelligent Router: Active

Current Metrics:
- Active Flows: {metrics.get('active_flows', 'N/A')}
- CPU Usage: {metrics.get('cpu_usage', 0):.1f}%
- Memory Usage: {metrics.get('memory_usage', 0):.1f}%
- Network Throughput: {metrics.get('network_throughput', 0):.0f} Mbps
- Average Latency: {metrics.get('average_latency', 0):.1f} ms

Performance Summary:
- Traffic Classification Accuracy: {metrics.get('traffic_accuracy', 0)*100:.1f}%
- Routing Success Rate: {metrics.get('routing_success', 0)*100:.1f}%
- Congestion Prediction MAE: {metrics.get('congestion_mae', 0):.3f}
"""
            
            self.status_text.delete(1.0, tk.END)
            self.status_text.insert(1.0, status_info)
            
            # Check for alerts
            self.check_alerts(metrics)
            
        except Exception as e:
            print(f"Status update error: {e}")
    
    def check_alerts(self, metrics: Dict):
        """Check for alert conditions"""
        alerts = []
        
        # Check thresholds
        if metrics.get('traffic_accuracy', 1.0) < 0.8:
            alerts.append("LOW ACCURACY: Traffic classification below 80%")
        
        if metrics.get('routing_success', 1.0) < 0.85:
            alerts.append("LOW SUCCESS: Routing success rate below 85%")
        
        if metrics.get('packet_loss_rate', 0.0) > 0.05:
            alerts.append("HIGH LOSS: Packet loss rate above 5%")
        
        if metrics.get('average_latency', 0.0) > 100:
            alerts.append("HIGH LATENCY: Average latency above 100ms")
        
        if metrics.get('cpu_usage', 0.0) > 90:
            alerts.append("HIGH CPU: CPU usage above 90%")
        
        # Add new alerts to listbox
        for alert in alerts:
            timestamp = datetime.now().strftime('%H:%M:%S')
            alert_msg = f"[{timestamp}] {alert}"
            
            # Check if alert already exists
            existing_alerts = [self.alert_listbox.get(i) for i in range(self.alert_listbox.size())]
            if alert_msg not in existing_alerts:
                self.alert_listbox.insert(0, alert_msg)
                
                # Keep only last 50 alerts
                if self.alert_listbox.size() > 50:
                    self.alert_listbox.delete(50, tk.END)
    
    def refresh_history(self):
        """Refresh historical data display"""
        # This would update the historical plots based on selected time range
        pass
    
    def export_data(self):
        """Export monitoring data"""
        from tkinter import filedialog
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if filename:
            self.monitor.export_metrics(filename)
            self.status_var.set(f"Data exported to {filename}")
    
    def run(self):
        """Run the GUI"""
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()
    
    def on_closing(self):
        """Handle window closing"""
        self.stop_monitoring()
        self.root.destroy()


def main():
    """Main function for monitoring tool"""
    import argparse
    
    parser = argparse.ArgumentParser(description='AI-SDN Performance Monitor')
    parser.add_argument('--mode', choices=['gui', 'cli'], default='gui',
                       help='Monitoring mode')
    parser.add_argument('--duration', type=int, default=0,
                       help='Monitoring duration in seconds (0 for continuous)')
    parser.add_argument('--interval', type=int, default=5,
                       help='Update interval in seconds')
    
    args = parser.parse_args()
    
    # Create monitor
    monitor = PerformanceMonitor()
    
    if args.mode == 'gui':
        # Run GUI
        gui = MonitoringGUI(monitor)
        gui.run()
    else:
        # Run CLI mode
        monitor.start_monitoring(args.interval)
        
        try:
            if args.duration > 0:
                # Run for specified duration
                time.sleep(args.duration)
            else:
                # Run until interrupted
                print("Monitoring started. Press Ctrl+C to stop.")
                while True:
                    metrics = monitor.get_current_metrics()
                    print(f"\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                    for key, value in metrics.items():
                        if key != 'timestamp':
                            print(f"  {key}: {value}")
                    time.sleep(args.interval)
                    
        except KeyboardInterrupt:
            print("\nMonitoring stopped by user")
        finally:
            monitor.stop_monitoring()


if __name__ == "__main__":
    main()
