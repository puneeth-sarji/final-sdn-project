"""
Mininet Network Topology for AI-SDN Controller Testing
Creates various network topologies for simulation and testing
"""

from mininet.net import Mininet
from mininet.node import Controller, RemoteController, OVSSwitch
from mininet.cli import CLI
from mininet.log import setLogLevel, info
from mininet.link import TCLink
import time
import random
import threading
from typing import Dict, List, Optional

class AISDNTopology:
    """
    Custom network topologies for AI-SDN testing
    """
    
    def __init__(self, controller_ip: str = '127.0.0.1', controller_port: int = 6633):
        self.controller_ip = controller_ip
        self.controller_port = controller_port
        self.net = None
        self.traffic_generators = []
        
    def create_mesh_topology(self, num_switches: int = 6, hosts_per_switch: int = 2) -> Mininet:
        """
        Create a mesh topology with multiple switches and hosts
        
        Args:
            num_switches: Number of switches in the mesh
            hosts_per_switch: Number of hosts per switch
            
        Returns:
            Configured Mininet network
        """
        info("*** Creating mesh topology with %d switches\n" % num_switches)
        
        # Create network with remote controller
        self.net = Mininet(
            controller=RemoteController,
            switch=OVSSwitch,
            link=TCLink,
            autoSetMacs=True,
            autoStaticArp=True
        )
        
        # Add controller
        controller = self.net.addController(
            'c0',
            controller=RemoteController,
            ip=self.controller_ip,
            port=self.controller_port
        )
        
        # Add switches
        switches = []
        for i in range(num_switches):
            switch = self.net.addSwitch(f's{i+1}')
            switches.append(switch)
        
        # Add hosts
        hosts = []
        for i, switch in enumerate(switches):
            for j in range(hosts_per_switch):
                host_name = f'h{i*hosts_per_switch + j + 1}'
                host = self.net.addHost(host_name)
                hosts.append(host)
                
                # Connect host to switch with bandwidth and delay constraints
                self.net.addLink(
                    host, switch,
                    bw=100,  # 100 Mbps
                    delay='1ms',
                    loss=0.1  # 0.1% packet loss
                )
        
        # Create mesh links between switches
        for i in range(num_switches):
            for j in range(i + 1, num_switches):
                # Vary link characteristics for realistic simulation
                bandwidth = random.randint(500, 1000)  # 500-1000 Mbps
                delay = random.randint(1, 10)  # 1-10 ms
                loss = random.uniform(0, 0.5)  # 0-0.5% loss
                
                self.net.addLink(
                    switches[i], switches[j],
                    bw=bandwidth,
                    delay=f'{delay}ms',
                    loss=loss
                )
        
        return self.net
    
    def create_tree_topology(self, depth: int = 3, fanout: int = 2) -> Mininet:
        """
        Create a tree topology
        
        Args:
            depth: Depth of the tree
            fanout: Number of children per node
            
        Returns:
            Configured Mininet network
        """
        info("*** Creating tree topology (depth=%d, fanout=%d)\n" % (depth, fanout))
        
        self.net = Mininet(
            controller=RemoteController,
            switch=OVSSwitch,
            link=TCLink,
            autoSetMacs=True,
            autoStaticArp=True
        )
        
        # Add controller
        controller = self.net.addController(
            'c0',
            controller=RemoteController,
            ip=self.controller_ip,
            port=self.controller_port
        )
        
        switches = []
        hosts = []
        
        # Create switches in tree structure
        switch_id = 1
        for level in range(depth):
            level_switches = []
            num_switches_in_level = fanout ** level
            
            for i in range(num_switches_in_level):
                switch = self.net.addSwitch(f's{switch_id}')
                switches.append(switch)
                level_switches.append(switch)
                switch_id += 1
            
            # Connect to previous level
            if level > 0:
                prev_level_start = len(switches) - num_switches_in_level - (fanout ** (level - 1))
                for i, switch in enumerate(level_switches):
                    parent_idx = prev_level_start + (i // fanout)
                    parent_switch = switches[parent_idx]
                    
                    # Add link with varying characteristics
                    bandwidth = 1000 - (level * 200)  # Decrease bandwidth at lower levels
                    delay = level + 1  # Increase delay at lower levels
                    
                    self.net.addLink(
                        parent_switch, switch,
                        bw=max(bandwidth, 100),
                        delay=f'{delay}ms'
                    )
        
        # Add hosts to leaf switches
        host_id = 1
        leaf_switches = switches[-(fanout ** (depth - 1)):]  # Last level switches
        
        for switch in leaf_switches:
            for i in range(2):  # 2 hosts per leaf switch
                host = self.net.addHost(f'h{host_id}')
                hosts.append(host)
                
                self.net.addLink(
                    host, switch,
                    bw=100,
                    delay='1ms'
                )
                host_id += 1
        
        return self.net
    
    def create_datacenter_topology(self) -> Mininet:
        """
        Create a data center-like topology with core, aggregation, and edge layers
        
        Returns:
            Configured Mininet network
        """
        info("*** Creating data center topology\n")
        
        self.net = Mininet(
            controller=RemoteController,
            switch=OVSSwitch,
            link=TCLink,
            autoSetMacs=True,
            autoStaticArp=True
        )
        
        # Add controller
        controller = self.net.addController(
            'c0',
            controller=RemoteController,
            ip=self.controller_ip,
            port=self.controller_port
        )
        
        # Core layer (2 switches)
        core1 = self.net.addSwitch('core1')
        core2 = self.net.addSwitch('core2')
        
        # Core interconnection
        self.net.addLink(core1, core2, bw=10000, delay='0.1ms')  # 10 Gbps
        
        # Aggregation layer (4 switches)
        agg_switches = []
        for i in range(4):
            agg_switch = self.net.addSwitch(f'agg{i+1}')
            agg_switches.append(agg_switch)
            
            # Connect to both core switches
            self.net.addLink(agg_switch, core1, bw=1000, delay='0.5ms')  # 1 Gbps
            self.net.addLink(agg_switch, core2, bw=1000, delay='0.5ms')  # 1 Gbps
        
        # Edge layer (8 switches, 2 per aggregation switch)
        edge_switches = []
        for i, agg_switch in enumerate(agg_switches):
            for j in range(2):
                edge_switch = self.net.addSwitch(f'edge{i*2+j+1}')
                edge_switches.append(edge_switch)
                
                # Connect to aggregation switch
                self.net.addLink(edge_switch, agg_switch, bw=1000, delay='0.5ms')
        
        # Add hosts (4 per edge switch)
        host_id = 1
        for edge_switch in edge_switches:
            for i in range(4):
                host = self.net.addHost(f'h{host_id}')
                
                # Connect host to edge switch
                self.net.addLink(
                    host, edge_switch,
                    bw=100,  # 100 Mbps
                    delay='1ms'
                )
                host_id += 1
        
        return self.net
    
    def start_network(self):
        """Start the Mininet network"""
        if self.net:
            info("*** Starting network\n")
            self.net.start()
            
            # Wait for controller connection
            info("*** Waiting for controller connection\n")
            time.sleep(3)
            
            # Test connectivity
            info("*** Testing connectivity\n")
            self.net.pingAll()
            
            info("*** Network started successfully\n")
    
    def stop_network(self):
        """Stop the Mininet network"""
        if self.net:
            info("*** Stopping network\n")
            self.net.stop()
    
    def generate_traffic(self, duration: int = 60, traffic_types: List[str] = None):
        """
        Generate various types of network traffic for testing
        
        Args:
            duration: Duration of traffic generation in seconds
            traffic_types: Types of traffic to generate
        """
        if not self.net:
            info("*** Network not started\n")
            return
        
        if traffic_types is None:
            traffic_types = ['web', 'video', 'voip', 'ftp', 'p2p']
        
        hosts = self.net.hosts
        if len(hosts) < 2:
            info("*** Need at least 2 hosts for traffic generation\n")
            return
        
        info(f"*** Generating traffic for {duration} seconds\n")
        
        # Start traffic generators in separate threads
        for traffic_type in traffic_types:
            thread = threading.Thread(
                target=self._generate_traffic_type,
                args=(traffic_type, duration, hosts)
            )
            thread.daemon = True
            thread.start()
            self.traffic_generators.append(thread)
        
        # Wait for traffic generation to complete
        for thread in self.traffic_generators:
            thread.join()
        
        info("*** Traffic generation completed\n")
    
    def _generate_traffic_type(self, traffic_type: str, duration: int, hosts: List):
        """Generate specific type of traffic"""
        start_time = time.time()
        
        while time.time() - start_time < duration:
            # Select random source and destination
            src_host = random.choice(hosts)
            dst_host = random.choice([h for h in hosts if h != src_host])
            
            if traffic_type == 'web':
                # HTTP traffic
                self._generate_http_traffic(src_host, dst_host)
            elif traffic_type == 'video':
                # Video streaming traffic
                self._generate_video_traffic(src_host, dst_host)
            elif traffic_type == 'voip':
                # VoIP traffic
                self._generate_voip_traffic(src_host, dst_host)
            elif traffic_type == 'ftp':
                # File transfer traffic
                self._generate_ftp_traffic(src_host, dst_host)
            elif traffic_type == 'p2p':
                # P2P traffic
                self._generate_p2p_traffic(src_host, dst_host)
            
            # Wait before next traffic burst
            time.sleep(random.uniform(0.1, 2.0))
    
    def _generate_http_traffic(self, src_host, dst_host):
        """Generate HTTP-like traffic"""
        # Simulate HTTP request/response
        cmd = f'timeout 1 wget -q -O /dev/null http://{dst_host.IP()}:8000/ &'
        src_host.cmd(cmd)
    
    def _generate_video_traffic(self, src_host, dst_host):
        """Generate video streaming traffic"""
        # Simulate video streaming with iperf
        cmd = f'timeout 2 iperf -c {dst_host.IP()} -u -b 2M -t 1 &'
        src_host.cmd(cmd)
    
    def _generate_voip_traffic(self, src_host, dst_host):
        """Generate VoIP-like traffic"""
        # Simulate VoIP with small UDP packets
        cmd = f'timeout 1 iperf -c {dst_host.IP()} -u -b 64K -l 160 -t 1 &'
        src_host.cmd(cmd)
    
    def _generate_ftp_traffic(self, src_host, dst_host):
        """Generate FTP-like traffic"""
        # Simulate large file transfer
        cmd = f'timeout 5 iperf -c {dst_host.IP()} -t 3 &'
        src_host.cmd(cmd)
    
    def _generate_p2p_traffic(self, src_host, dst_host):
        """Generate P2P-like traffic"""
        # Simulate P2P with random ports
        port = random.randint(6000, 7000)
        cmd = f'timeout 2 iperf -c {dst_host.IP()} -p {port} -t 1 &'
        src_host.cmd(cmd)
    
    def start_iperf_servers(self):
        """Start iperf servers on all hosts"""
        if not self.net:
            return
        
        info("*** Starting iperf servers\n")
        for host in self.net.hosts:
            # Start TCP iperf server
            host.cmd('iperf -s &')
            # Start UDP iperf server
            host.cmd('iperf -s -u &')
            # Start HTTP server for web traffic simulation
            host.cmd('python -m SimpleHTTPServer 8000 &')
    
    def run_cli(self):
        """Run Mininet CLI for interactive testing"""
        if self.net:
            info("*** Running CLI\n")
            CLI(self.net)
    
    def run_performance_test(self, test_duration: int = 120):
        """
        Run comprehensive performance test
        
        Args:
            test_duration: Duration of the test in seconds
        """
        if not self.net:
            info("*** Network not started\n")
            return
        
        info(f"*** Running performance test for {test_duration} seconds\n")
        
        # Start iperf servers
        self.start_iperf_servers()
        
        # Generate mixed traffic
        self.generate_traffic(
            duration=test_duration,
            traffic_types=['web', 'video', 'voip', 'ftp', 'p2p']
        )
        
        # Collect statistics (this would be done by the controller)
        info("*** Performance test completed\n")


def create_and_run_topology(topology_type: str = 'mesh', run_cli: bool = True):
    """
    Create and run a specific topology
    
    Args:
        topology_type: Type of topology ('mesh', 'tree', 'datacenter')
        run_cli: Whether to run interactive CLI
    """
    setLogLevel('info')
    
    # Create topology
    topo = AISDNTopology()
    
    if topology_type == 'mesh':
        net = topo.create_mesh_topology(num_switches=6, hosts_per_switch=2)
    elif topology_type == 'tree':
        net = topo.create_tree_topology(depth=3, fanout=2)
    elif topology_type == 'datacenter':
        net = topo.create_datacenter_topology()
    else:
        info(f"*** Unknown topology type: {topology_type}\n")
        return
    
    try:
        # Start network
        topo.start_network()
        
        if run_cli:
            # Run interactive CLI
            topo.run_cli()
        else:
            # Run automated performance test
            topo.run_performance_test(test_duration=60)
        
    except KeyboardInterrupt:
        info("*** Interrupted by user\n")
    finally:
        # Clean up
        topo.stop_network()


if __name__ == '__main__':
    import sys
    
    topology_type = 'mesh'
    run_cli = True
    
    if len(sys.argv) > 1:
        topology_type = sys.argv[1]
    if len(sys.argv) > 2:
        run_cli = sys.argv[2].lower() == 'true'
    
    create_and_run_topology(topology_type, run_cli)
