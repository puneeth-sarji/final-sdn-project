"""
AI-Powered SDN Controller using Ryu
Integrates traffic classification, congestion prediction, and intelligent routing
"""

import logging
import json
import time
import threading
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Any, Optional

from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, ipv4, tcp, udp, icmp
from ryu.topology import event, switches
from ryu.topology.api import get_switch, get_link
import networkx as nx

# Import our AI models
from models.traffic_classifier import TrafficClassifier
from models.congestion_predictor import CongestionPredictor
from models.intelligent_routing import IntelligentRouter
from config import *

class AISDNController(app_manager.RyuApp):
    """
    AI-Powered SDN Controller
    Combines ML models for intelligent traffic management
    """
    
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    
    def __init__(self, *args, **kwargs):
        super(AISDNController, self).__init__(*args, **kwargs)
        
        # Network topology
        self.topology = nx.DiGraph()
        self.switches = {}
        self.links = {}
        self.hosts = {}
        
        # Flow management
        self.flow_stats = defaultdict(dict)
        self.port_stats = defaultdict(dict)
        self.active_flows = {}
        self.flow_counter = 0
        
        # AI Models
        self.traffic_classifier = None
        self.congestion_predictor = None
        self.intelligent_router = None
        self._initialize_ai_models()
        
        # Data collection
        self.stats_collection_thread = None
        self.stats_running = False
        
        # Performance monitoring
        self.performance_metrics = {
            'total_flows': 0,
            'classified_flows': 0,
            'rerouted_flows': 0,
            'blocked_flows': 0,
            'avg_response_time': 0
        }
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        self.logger.info("AI-SDN Controller initialized")
    
    def _initialize_ai_models(self):
        """Initialize and load pre-trained AI models"""
        try:
            # Traffic Classification Model
            self.traffic_classifier = TrafficClassifier(
                model_type=TRAFFIC_CLASSIFICATION['model_type']
            )
            
            # Try to load pre-trained model, otherwise train on synthetic data
            try:
                self.traffic_classifier.load_model()
                self.logger.info("Loaded pre-trained traffic classification model")
            except:
                self.logger.info("Training new traffic classification model...")
                from models.traffic_classifier import create_synthetic_data
                X, y = create_synthetic_data(5000)
                self.traffic_classifier.train(X, y)
                self.traffic_classifier.save_model()
            
            # Congestion Prediction Model
            self.congestion_predictor = CongestionPredictor(
                model_type=CONGESTION_PREDICTION['model_type']
            )
            
            try:
                self.congestion_predictor.load_model()
                self.logger.info("Loaded pre-trained congestion prediction model")
            except:
                self.logger.info("Training new congestion prediction model...")
                from models.congestion_predictor import create_synthetic_network_data
                network_data = create_synthetic_network_data(50, 100)
                self.congestion_predictor.train(network_data)
                self.congestion_predictor.save_model()
            
            # Intelligent Routing Model
            self.intelligent_router = IntelligentRouter(
                algorithm=REINFORCEMENT_LEARNING['algorithm']
            )
            
            try:
                self.intelligent_router.load_model()
                self.logger.info("Loaded pre-trained intelligent routing model")
            except:
                self.logger.info("Training new intelligent routing model...")
                self.intelligent_router.train(num_episodes=1000)
                self.intelligent_router.save_model()
            
            self.logger.info("All AI models initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Error initializing AI models: {e}")
            # Initialize with default models
            self.traffic_classifier = TrafficClassifier()
            self.congestion_predictor = CongestionPredictor()
            self.intelligent_router = IntelligentRouter()
    
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        """Handle switch connection"""
        datapath = ev.msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        
        # Install default flow (table-miss flow)
        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER,
                                        ofproto.OFPCML_NO_BUFFER)]
        self.add_flow(datapath, 0, match, actions)
        
        self.logger.info(f"Switch {datapath.id} connected")
    
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev):
        """Handle incoming packets"""
        start_time = time.time()
        
        msg = ev.msg
        datapath = msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        in_port = msg.match['in_port']
        
        pkt = packet.Packet(msg.data)
        eth_pkt = pkt.get_protocol(ethernet.ethernet)
        
        if eth_pkt.ethertype == 0x88cc:  # LLDP packet
            return
        
        # Extract packet information
        packet_info = self._extract_packet_info(pkt, in_port, datapath.id)
        
        # Classify traffic using AI
        traffic_class, confidence = self._classify_traffic(packet_info)
        
        # Get network congestion predictions
        congestion_probs = self._predict_congestion()
        
        # Make intelligent routing decision
        src_switch = f"s{datapath.id}"
        dst_switch = self._find_destination_switch(eth_pkt.dst)
        
        if dst_switch:
            path, strategy = self._intelligent_routing_decision(
                src_switch, dst_switch, traffic_class, congestion_probs
            )
            
            if path and len(path) > 1:
                # Install flow rules along the path
                self._install_path_flows(path, packet_info, traffic_class, msg)
                
                # Update performance metrics
                self.performance_metrics['total_flows'] += 1
                self.performance_metrics['classified_flows'] += 1
                
                # Log decision
                self.logger.info(f"Flow routed: {traffic_class} via {strategy} "
                               f"(confidence: {confidence:.2f})")
            else:
                # No valid path found, drop packet
                self.performance_metrics['blocked_flows'] += 1
                self.logger.warning(f"No valid path found for flow to {dst_switch}")
                return
        else:
            # Flood if destination unknown
            self._flood_packet(msg, datapath, in_port)
        
        # Update response time metric
        response_time = (time.time() - start_time) * 1000  # ms
        self.performance_metrics['avg_response_time'] = (
            (self.performance_metrics['avg_response_time'] * 
             (self.performance_metrics['total_flows'] - 1) + response_time) /
            self.performance_metrics['total_flows']
        )
    
    def _extract_packet_info(self, pkt: packet.Packet, in_port: int, switch_id: int) -> Dict:
        """Extract relevant information from packet"""
        eth_pkt = pkt.get_protocol(ethernet.ethernet)
        ip_pkt = pkt.get_protocol(ipv4.ipv4)
        tcp_pkt = pkt.get_protocol(tcp.tcp)
        udp_pkt = pkt.get_protocol(udp.udp)
        icmp_pkt = pkt.get_protocol(icmp.icmp)
        
        packet_info = {
            'switch_id': switch_id,
            'in_port': in_port,
            'eth_src': eth_pkt.src,
            'eth_dst': eth_pkt.dst,
            'packet_size': len(pkt.data),
            'timestamp': time.time()
        }
        
        if ip_pkt:
            packet_info.update({
                'ip_src': ip_pkt.src,
                'ip_dst': ip_pkt.dst,
                'protocol': ip_pkt.proto,
                'ttl': ip_pkt.ttl
            })
        
        if tcp_pkt:
            packet_info.update({
                'src_port': tcp_pkt.src_port,
                'dst_port': tcp_pkt.dst_port,
                'tcp_flags': tcp_pkt.bits
            })
        elif udp_pkt:
            packet_info.update({
                'src_port': udp_pkt.src_port,
                'dst_port': udp_pkt.dst_port,
                'tcp_flags': 0
            })
        else:
            packet_info.update({
                'src_port': 0,
                'dst_port': 0,
                'tcp_flags': 0
            })
        
        return packet_info
    
    def _classify_traffic(self, packet_info: Dict) -> Tuple[str, float]:
        """Classify traffic using AI model"""
        try:
            # Convert packet info to flow stats format
            flow_stats = {
                'packet_count': 1,  # Single packet for now
                'byte_count': packet_info['packet_size'],
                'duration': 1,
                'packet_sizes': [packet_info['packet_size']],
                'inter_arrival_times': [0.1],  # Default
                'protocol': packet_info.get('protocol', 0),
                'src_port': packet_info.get('src_port', 0),
                'dst_port': packet_info.get('dst_port', 0),
                'tcp_flags': packet_info.get('tcp_flags', 0)
            }
            
            # Use AI model for classification
            if self.traffic_classifier and self.traffic_classifier.is_trained:
                return self.traffic_classifier.predict(flow_stats)
            else:
                # Fallback to rule-based classification
                return self._rule_based_classification(packet_info)
                
        except Exception as e:
            self.logger.error(f"Error in traffic classification: {e}")
            return 'Other', 0.5
    
    def _rule_based_classification(self, packet_info: Dict) -> Tuple[str, float]:
        """Fallback rule-based traffic classification"""
        dst_port = packet_info.get('dst_port', 0)
        protocol = packet_info.get('protocol', 0)
        
        # Simple port-based classification
        if protocol == 17:  # UDP
            if dst_port in [5060, 5061]:  # SIP
                return 'VoIP', 0.8
            elif dst_port in range(16384, 32768):  # RTP range
                return 'VoIP', 0.7
        elif protocol == 6:  # TCP
            if dst_port in [80, 443, 8080]:
                return 'Web', 0.8
            elif dst_port in [20, 21]:
                return 'FTP', 0.8
            elif dst_port in [1935, 554]:  # RTMP, RTSP
                return 'Video', 0.7
        
        return 'Other', 0.5
    
    def _predict_congestion(self) -> Dict:
        """Predict congestion for all links"""
        congestion_probs = {}
        
        try:
            for link in self.links.values():
                src_switch = link['src']['dpid']
                dst_switch = link['dst']['dpid']
                link_key = (f"s{src_switch}", f"s{dst_switch}")
                
                # Get current network stats for this link
                network_stats = self._get_link_stats(link_key)
                
                if self.congestion_predictor and self.congestion_predictor.is_trained:
                    prob, _ = self.congestion_predictor.predict(network_stats)
                    congestion_probs[link_key] = prob
                else:
                    # Fallback to utilization-based prediction
                    utilization = network_stats.get('link_utilization', 0.1)
                    congestion_probs[link_key] = min(utilization, 0.9)
                    
        except Exception as e:
            self.logger.error(f"Error in congestion prediction: {e}")
            # Return default low congestion
            for link in self.links.values():
                src_switch = link['src']['dpid']
                dst_switch = link['dst']['dpid']
                link_key = (f"s{src_switch}", f"s{dst_switch}")
                congestion_probs[link_key] = 0.1
        
        return congestion_probs
    
    def _get_link_stats(self, link_key: Tuple[str, str]) -> Dict:
        """Get current statistics for a link"""
        # This would normally query actual switch statistics
        # For now, return simulated stats
        import random
        
        return {
            'link_utilization': random.uniform(0.1, 0.8),
            'queue_length': random.randint(0, 100),
            'packet_loss_rate': random.uniform(0, 0.05),
            'bandwidth_usage': random.uniform(100, 900),
            'latency': random.uniform(1, 50),
            'jitter': random.uniform(0, 10)
        }
    
    def _intelligent_routing_decision(self, src: str, dst: str, traffic_class: str, 
                                    congestion_probs: Dict) -> Tuple[List[str], str]:
        """Make intelligent routing decision using RL"""
        try:
            if self.intelligent_router:
                # Update router's topology with current network state
                self.intelligent_router.environment.topology = self._get_networkx_topology()
                
                # Get routing decision
                path, strategy = self.intelligent_router.select_path(
                    src, dst, traffic_class, congestion_probs
                )
                
                return path, strategy
            else:
                # Fallback to shortest path
                if self.topology.has_node(src) and self.topology.has_node(dst):
                    try:
                        path = nx.shortest_path(self.topology, src, dst)
                        return path, 'shortest_path'
                    except nx.NetworkXNoPath:
                        return [], 'no_path'
                return [], 'no_path'
                
        except Exception as e:
            self.logger.error(f"Error in intelligent routing: {e}")
            return [], 'error'
    
    def _get_networkx_topology(self) -> nx.Graph:
        """Convert current topology to NetworkX graph"""
        G = nx.Graph()
        
        # Add switches as nodes
        for switch_id in self.switches:
            G.add_node(f"s{switch_id}")
        
        # Add links as edges
        for link in self.links.values():
            src = f"s{link['src']['dpid']}"
            dst = f"s{link['dst']['dpid']}"
            G.add_edge(src, dst, weight=1)
        
        return G
    
    def _find_destination_switch(self, eth_dst: str) -> Optional[str]:
        """Find the switch where destination host is connected"""
        # This would normally use host discovery
        # For now, return a random switch for demo
        if self.switches:
            import random
            switch_id = random.choice(list(self.switches.keys()))
            return f"s{switch_id}"
        return None
    
    def _install_path_flows(self, path: List[str], packet_info: Dict, 
                          traffic_class: str, msg) -> None:
        """Install flow rules along the selected path"""
        if len(path) < 2:
            return
        
        datapath = msg.datapath
        parser = datapath.ofproto_parser
        ofproto = datapath.ofproto
        
        # Create match based on packet info
        match = parser.OFPMatch(
            in_port=msg.match['in_port'],
            eth_dst=packet_info['eth_dst']
        )
        
        # Determine output port (simplified)
        out_port = self._get_output_port(path, packet_info['switch_id'])
        
        if out_port:
            # Create actions with QoS
            actions = self._create_qos_actions(parser, out_port, traffic_class)
            
            # Set flow priority based on traffic class
            priority = self._get_flow_priority(traffic_class)
            
            # Install flow
            self.add_flow(datapath, priority, match, actions)
            
            # Send packet out
            out = parser.OFPPacketOut(
                datapath=datapath,
                buffer_id=msg.buffer_id,
                in_port=msg.match['in_port'],
                actions=actions,
                data=msg.data
            )
            datapath.send_msg(out)
    
    def _get_output_port(self, path: List[str], switch_id: int) -> Optional[int]:
        """Get output port for next hop in path"""
        current_switch = f"s{switch_id}"
        
        try:
            current_index = path.index(current_switch)
            if current_index < len(path) - 1:
                next_switch = path[current_index + 1]
                # Find the port connecting to next switch
                # This would normally query the topology
                return 1  # Simplified
        except ValueError:
            pass
        
        return None
    
    def _create_qos_actions(self, parser, out_port: int, traffic_class: str) -> List:
        """Create QoS-aware actions"""
        actions = []
        
        # Get QoS configuration for traffic class
        qos_config = QOS_CONFIG['priority_classes'].get(traffic_class, 
                                                       QOS_CONFIG['priority_classes']['Other'])
        
        # Set DSCP marking based on priority
        if qos_config['priority'] <= 2:  # High priority
            actions.append(parser.OFPActionSetField(ip_dscp=46))  # EF
        elif qos_config['priority'] <= 4:  # Medium priority
            actions.append(parser.OFPActionSetField(ip_dscp=34))  # AF41
        else:  # Low priority
            actions.append(parser.OFPActionSetField(ip_dscp=0))   # BE
        
        # Output action
        actions.append(parser.OFPActionOutput(out_port))
        
        return actions
    
    def _get_flow_priority(self, traffic_class: str) -> int:
        """Get flow priority based on traffic class"""
        qos_config = QOS_CONFIG['priority_classes'].get(traffic_class,
                                                       QOS_CONFIG['priority_classes']['Other'])
        return 1000 + (6 - qos_config['priority']) * 100
    
    def _flood_packet(self, msg, datapath, in_port):
        """Flood packet to all ports except input port"""
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        
        actions = [parser.OFPActionOutput(ofproto.OFPP_FLOOD)]
        
        out = parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=msg.buffer_id,
            in_port=in_port,
            actions=actions,
            data=msg.data
        )
        datapath.send_msg(out)
    
    def add_flow(self, datapath, priority, match, actions, buffer_id=None):
        """Add a flow entry to the switch"""
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        
        if buffer_id:
            mod = parser.OFPFlowMod(datapath=datapath, buffer_id=buffer_id,
                                  priority=priority, match=match, instructions=inst)
        else:
            mod = parser.OFPFlowMod(datapath=datapath, priority=priority,
                                  match=match, instructions=inst)
        
        datapath.send_msg(mod)
    
    @set_ev_cls(event.EventSwitchEnter)
    def switch_enter_handler(self, ev):
        """Handle switch connection"""
        switch = ev.switch
        self.switches[switch.dp.id] = switch
        self.topology.add_node(f"s{switch.dp.id}")
        self.logger.info(f"Switch s{switch.dp.id} entered")
    
    @set_ev_cls(event.EventSwitchLeave)
    def switch_leave_handler(self, ev):
        """Handle switch disconnection"""
        switch = ev.switch
        if switch.dp.id in self.switches:
            del self.switches[switch.dp.id]
            self.topology.remove_node(f"s{switch.dp.id}")
        self.logger.info(f"Switch s{switch.dp.id} left")
    
    @set_ev_cls(event.EventLinkAdd)
    def link_add_handler(self, ev):
        """Handle link addition"""
        link = ev.link
        self.links[link] = {
            'src': {'dpid': link.src.dpid, 'port': link.src.port_no},
            'dst': {'dpid': link.dst.dpid, 'port': link.dst.port_no}
        }
        
        src_node = f"s{link.src.dpid}"
        dst_node = f"s{link.dst.dpid}"
        self.topology.add_edge(src_node, dst_node)
        
        self.logger.info(f"Link added: {src_node} -> {dst_node}")
    
    @set_ev_cls(event.EventLinkDelete)
    def link_delete_handler(self, ev):
        """Handle link deletion"""
        link = ev.link
        if link in self.links:
            del self.links[link]
        
        src_node = f"s{link.src.dpid}"
        dst_node = f"s{link.dst.dpid}"
        
        if self.topology.has_edge(src_node, dst_node):
            self.topology.remove_edge(src_node, dst_node)
        
        self.logger.info(f"Link deleted: {src_node} -> {dst_node}")
    
    def start_stats_collection(self):
        """Start periodic statistics collection"""
        if not self.stats_running:
            self.stats_running = True
            self.stats_collection_thread = threading.Thread(target=self._collect_stats)
            self.stats_collection_thread.daemon = True
            self.stats_collection_thread.start()
            self.logger.info("Statistics collection started")
    
    def _collect_stats(self):
        """Collect network statistics periodically"""
        while self.stats_running:
            try:
                # Collect flow and port statistics
                for switch in self.switches.values():
                    self._request_stats(switch.dp)
                
                # Update AI models with collected data
                self._update_ai_models()
                
                time.sleep(NETWORK_CONFIG['stats_collection_interval'])
                
            except Exception as e:
                self.logger.error(f"Error in stats collection: {e}")
    
    def _request_stats(self, datapath):
        """Request statistics from switch"""
        parser = datapath.ofproto_parser
        ofproto = datapath.ofproto
        
        # Request flow stats
        req = parser.OFPFlowStatsRequest(datapath)
        datapath.send_msg(req)
        
        # Request port stats
        req = parser.OFPPortStatsRequest(datapath, 0, ofproto.OFPP_ANY)
        datapath.send_msg(req)
    
    def _update_ai_models(self):
        """Update AI models with new data (online learning)"""
        try:
            # This would implement online learning updates
            # For now, just log that we're updating
            if len(self.flow_stats) > 0:
                self.logger.debug("Updating AI models with new data")
                
        except Exception as e:
            self.logger.error(f"Error updating AI models: {e}")
    
    def get_performance_metrics(self) -> Dict:
        """Get current performance metrics"""
        return {
            'controller_metrics': self.performance_metrics,
            'network_metrics': {
                'switches': len(self.switches),
                'links': len(self.links),
                'active_flows': len(self.active_flows)
            },
            'ai_metrics': {
                'traffic_classifier_trained': self.traffic_classifier.is_trained if self.traffic_classifier else False,
                'congestion_predictor_trained': self.congestion_predictor.is_trained if self.congestion_predictor else False,
                'routing_performance': self.intelligent_router.get_performance_metrics() if self.intelligent_router else {}
            }
        }
    
    def stop(self):
        """Stop the controller and cleanup"""
        self.stats_running = False
        if self.stats_collection_thread:
            self.stats_collection_thread.join()
        self.logger.info("AI-SDN Controller stopped")


if __name__ == "__main__":
    # This would be run by ryu-manager
    pass
