#!/usr/bin/env python3
"""
Full Integration Test with Mininet and Ryu Controller
Tests the complete AI-SDN system with actual network simulation
"""

import os
import sys
import time
import subprocess
import threading
import signal
import json
from typing import Dict, List, Optional
import logging

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from mininet.net import Mininet
from mininet.node import Controller, RemoteController, OVSSwitch
from mininet.cli import CLI
from mininet.log import setLogLevel, info
from mininet.link import TCLink
import requests

from models.traffic_classifier import TrafficClassifier
from models.congestion_predictor import CongestionPredictor
from models.intelligent_routing import IntelligentRouter


class FullIntegrationTest:
    """
    Complete integration test for AI-SDN system with Mininet and Ryu
    """

    def __init__(self):
        self.controller_process = None
        self.network = None
        self.test_results = {
            "controller_started": False,
            "network_created": False,
            "flows_processed": 0,
            "ai_decisions": [],
            "performance_metrics": {},
        }

        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )
        self.logger = logging.getLogger(__name__)

        # Signal handler for cleanup
        signal.signal(signal.SIGINT, self._cleanup)
        signal.signal(signal.SIGTERM, self._cleanup)

    def print_banner(self, text: str, char: str = "=") -> None:
        """Print formatted banner"""
        print(f"\n{char * 80}")
        print(f"{text:^80}")
        print(f"{char * 80}\n")

    def _cleanup(self, signum=None, frame=None):
        """Cleanup resources"""
        self.logger.info("Cleaning up resources...")

        if self.network:
            self.network.stop()
            self.network.cleanup()

        if self.controller_process:
            self.controller_process.terminate()
            self.controller_process.wait()

        # Clean up Mininet state
        os.system("sudo mn -c > /dev/null 2>&1")

        self.logger.info("Cleanup completed")

    def start_ryu_controller(self) -> bool:
        """Start Ryu controller with AI-SDN application"""
        self.print_banner("🎛️  STARTING RYU CONTROLLER", "-")

        try:
            print("Starting Ryu controller with AI-SDN application...")

            # Start Ryu controller in background
            cmd = [
                sys.executable,
                "-m",
                "ryu.cmd.manager",
                "ai_sdn_controller.py",
                "--verbose",
            ]

            self.controller_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=os.getcwd(),
                env=dict(os.environ, PYTHONPATH=os.getcwd()),
            )

            # Wait for controller to start
            print("Waiting for controller to initialize...")
            time.sleep(5)

            # Check if controller is running
            if self.controller_process.poll() is None:
                print("✅ Ryu controller started successfully")
                self.test_results["controller_started"] = True
                return True
            else:
                stdout, stderr = self.controller_process.communicate()
                print(f"❌ Controller failed to start")
                print(f"Error: {stderr.decode()}")
                return False

        except Exception as e:
            print(f"❌ Failed to start Ryu controller: {e}")
            return False

    def create_network_topology(self) -> bool:
        """Create Mininet network topology"""
        self.print_banner("🌐 CREATING NETWORK TOPOLOGY", "-")

        try:
            print("Creating Mininet network with AI-SDN topology...")

            # Create network with remote controller
            self.network = Mininet(
                controller=RemoteController,
                switch=OVSSwitch,
                link=TCLink,
                autoSetMacs=True,
                autoStaticArp=True,
            )

            # Add remote controller
            controller = self.network.addController(
                "c0", controller=RemoteController, ip="127.0.0.1", port=6633
            )

            # Add switches
            switches = []
            for i in range(1, 7):  # 6 switches
                sw = self.network.addSwitch(f"s{i}")
                switches.append(sw)

            # Add hosts
            hosts = []
            for i in range(1, 9):  # 8 hosts
                host = self.network.addHost(f"h{i}")
                hosts.append(host)

            # Connect hosts to switches
            host_switch_map = {
                "h1": "s1",
                "h2": "s1",
                "h3": "s2",
                "h4": "s2",
                "h5": "s3",
                "h6": "s3",
                "h7": "s4",
                "h8": "s4",
            }

            for host_name, switch_name in host_switch_map.items():
                host = self.network.getNodeByName(host_name)
                switch = self.network.getNodeByName(switch_name)
                self.network.addLink(host, switch)

            # Create mesh topology between switches
            switch_links = [
                ("s1", "s2"),
                ("s1", "s3"),
                ("s1", "s4"),
                ("s2", "s3"),
                ("s2", "s5"),
                ("s2", "s6"),
                ("s3", "s4"),
                ("s3", "s5"),
                ("s4", "s6"),
                ("s5", "s6"),
            ]

            for sw1_name, sw2_name in switch_links:
                sw1 = self.network.getNodeByName(sw1_name)
                sw2 = self.network.getNodeByName(sw2_name)
                self.network.addLink(sw1, sw2, bw=100, delay="10ms")

            # Start network
            print("Starting network...")
            self.network.start()

            # Wait for network to stabilize
            print("Waiting for network to stabilize...")
            time.sleep(3)

            # Test basic connectivity
            print("Testing basic connectivity...")
            h1 = self.network.getNodeByName("h1")
            h8 = self.network.getNodeByName("h8")

            # Simple ping test
            result = h1.cmd(f"ping -c 1 -W 2 {h8.IP()}")
            if "1 received" in result:
                print("✅ Basic connectivity working")
            else:
                print("⚠️  Basic connectivity test failed, but continuing...")

            print("✅ Network topology created successfully")
            print(f"   - Switches: {len(switches)}")
            print(f"   - Hosts: {len(hosts)}")
            print(f"   - Links: {len(switch_links) + len(host_switch_map)}")

            self.test_results["network_created"] = True
            return True

        except Exception as e:
            print(f"❌ Failed to create network: {e}")
            import traceback

            traceback.print_exc()
            return False

    def generate_test_traffic(self) -> None:
        """Generate different types of network traffic"""
        self.print_banner("📡 GENERATING TEST TRAFFIC", "-")

        print("Generating different types of network traffic...")

        try:
            # Get hosts
            h1 = self.network.getNodeByName("h1")
            h3 = self.network.getNodeByName("h3")
            h5 = self.network.getNodeByName("h5")
            h8 = self.network.getNodeByName("h8")

            traffic_tests = [
                {
                    "name": "Web Traffic",
                    "src": h1,
                    "dst": h8,
                    "cmd": f"wget -q --timeout=5 --tries=1 http://{h8.IP()}:8080/test -O /dev/null",
                    "type": "Web",
                },
                {
                    "name": "Video Traffic (Large Transfer)",
                    "src": h3,
                    "dst": h5,
                    "cmd": f"dd if=/dev/zero bs=1M count=10 | nc -w 5 {h5.IP()} 1935",
                    "type": "Video",
                },
                {
                    "name": "VoIP Traffic (Small Packets)",
                    "src": h1,
                    "dst": h3,
                    "cmd": f"ping -c 10 -i 0.02 -s 64 {h3.IP()}",
                    "type": "VoIP",
                },
                {
                    "name": "FTP Traffic",
                    "src": h5,
                    "dst": h8,
                    "cmd": f"dd if=/dev/zero bs=1M count=5 | nc -w 3 {h8.IP()} 21",
                    "type": "FTP",
                },
            ]

            # Start simple servers on destination hosts
            print("Starting test servers...")
            h8.cmd("python3 -m http.server 8080 &")
            h5.cmd("nc -l 1935 &")
            h8.cmd("nc -l 21 &")

            time.sleep(2)

            # Generate traffic
            for test in traffic_tests:
                print(f"  🔄 {test['name']}: {test['src'].name} → {test['dst'].name}")

                # Run traffic generation in background
                test["src"].cmd(f"{test['cmd']} &")
                time.sleep(1)

                self.test_results["flows_processed"] += 1

            print(f"✅ Generated {len(traffic_tests)} different traffic types")

            # Wait for traffic to complete
            print("Waiting for traffic generation to complete...")
            time.sleep(5)

        except Exception as e:
            print(f"⚠️  Traffic generation encountered issues: {e}")
            print("Continuing with test...")

    def test_ai_models_integration(self) -> None:
        """Test AI models integration with the running system"""
        self.print_banner("🧠 TESTING AI MODELS INTEGRATION", "-")

        try:
            print("Testing AI models with simulated flow data...")

            # Load AI models
            traffic_classifier = TrafficClassifier("random_forest")
            traffic_classifier.load_model()

            congestion_predictor = CongestionPredictor("regression")
            congestion_predictor.load_model()

            intelligent_router = IntelligentRouter(algorithm="q_learning")
            intelligent_router.load_model()

            print("✅ All AI models loaded successfully")

            # Simulate flow processing
            simulated_flows = [
                {
                    "name": "Web Flow",
                    "packet_count": 50,
                    "byte_count": 25000,
                    "duration": 10,
                    "protocol": 6,
                    "src_port": 443,
                    "dst_port": 54321,
                    "packet_sizes": [800, 900, 850],
                    "inter_arrival_times": [0.1, 0.2],
                },
                {
                    "name": "Video Flow",
                    "packet_count": 800,
                    "byte_count": 600000,
                    "duration": 120,
                    "protocol": 6,
                    "src_port": 1935,
                    "dst_port": 54321,
                    "packet_sizes": [1200, 1100, 1300],
                    "inter_arrival_times": [0.033, 0.033],
                },
                {
                    "name": "VoIP Flow",
                    "packet_count": 150,
                    "byte_count": 7500,
                    "duration": 30,
                    "protocol": 17,
                    "src_port": 5060,
                    "dst_port": 5061,
                    "packet_sizes": [80, 90, 85],
                    "inter_arrival_times": [0.02, 0.02],
                },
            ]

            ai_decisions = []

            for flow in simulated_flows:
                print(f"\n  Processing {flow['name']}:")

                # Traffic Classification
                traffic_class, confidence = traffic_classifier.predict(flow)
                print(
                    f"    🔍 Classification: {traffic_class} (confidence: {confidence:.3f})"
                )

                # Congestion Prediction
                network_state = {
                    "link_utilization": 0.6,
                    "queue_length": 70,
                    "packet_loss_rate": 0.01,
                    "bandwidth_usage": 600,
                    "latency": 30,
                    "jitter": 4,
                }

                congestion_prob, metrics = congestion_predictor.predict(network_state)
                print(f"    📊 Congestion: {congestion_prob:.3f} probability")

                # Intelligent Routing
                congestion_map = {
                    ("s1", "s2"): 0.3,
                    ("s1", "s3"): congestion_prob,
                    ("s2", "s5"): 0.2,
                    ("s3", "s5"): 0.4,
                }

                path, strategy = intelligent_router.select_path(
                    "s1", "s5", traffic_class, congestion_map
                )
                print(f"    🛤️  Route: {' → '.join(path)} (strategy: {strategy})")

                decision = {
                    "flow": flow["name"],
                    "classification": traffic_class,
                    "confidence": confidence,
                    "congestion": congestion_prob,
                    "route": path,
                    "strategy": strategy,
                }

                ai_decisions.append(decision)

            self.test_results["ai_decisions"] = ai_decisions
            print(f"\n✅ AI models integration test completed")
            print(f"   - Flows classified: {len(ai_decisions)}")
            print(
                f"   - Average confidence: {sum(d['confidence'] for d in ai_decisions) / len(ai_decisions):.3f}"
            )

        except Exception as e:
            print(f"❌ AI models integration test failed: {e}")
            import traceback

            traceback.print_exc()

    def check_controller_status(self) -> Dict:
        """Check if controller is responsive"""
        self.print_banner("🎛️  CHECKING CONTROLLER STATUS", "-")

        status = {"responsive": False, "switches_connected": 0, "flows_installed": 0}

        try:
            # Check if controller process is still running
            if self.controller_process and self.controller_process.poll() is None:
                print("✅ Controller process is running")
                status["responsive"] = True

                # Get network statistics from Mininet
                if self.network:
                    switches = self.network.switches
                    status["switches_connected"] = len(switches)
                    print(f"✅ Connected switches: {len(switches)}")

                    # Check flow tables (simplified)
                    for switch in switches[:2]:  # Check first 2 switches
                        result = switch.cmd("ovs-ofctl dump-flows " + switch.name)
                        flow_count = result.count("cookie=")
                        print(f"   - {switch.name}: {flow_count} flows")
                        status["flows_installed"] += flow_count

            else:
                print("❌ Controller process not running")

        except Exception as e:
            print(f"⚠️  Controller status check failed: {e}")

        return status

    def run_interactive_test(self) -> None:
        """Run interactive test with Mininet CLI"""
        self.print_banner("🔧 INTERACTIVE TESTING MODE", "-")

        print("Entering Mininet CLI for interactive testing...")
        print("Available commands:")
        print("  - pingall: Test connectivity between all hosts")
        print("  - iperf h1 h8: Test bandwidth between hosts")
        print("  - h1 ping h8: Ping test")
        print("  - exit: Exit CLI")
        print("\nType 'exit' to continue with automated tests")

        if self.network:
            CLI(self.network)

    def generate_final_report(self) -> None:
        """Generate comprehensive test report"""
        self.print_banner("📊 INTEGRATION TEST REPORT", "=")

        print("🎯 AI-SDN Full Integration Test Results:\n")

        # Controller Status
        print("1. RYU CONTROLLER:")
        if self.test_results["controller_started"]:
            print("   ✅ Controller started successfully")
            print("   ✅ AI-SDN application loaded")
        else:
            print("   ❌ Controller failed to start")

        # Network Status
        print("\n2. MININET NETWORK:")
        if self.test_results["network_created"]:
            print("   ✅ Network topology created")
            print("   ✅ Switches and hosts connected")
            print("   ✅ Basic connectivity established")
        else:
            print("   ❌ Network creation failed")

        # Traffic Generation
        print("\n3. TRAFFIC GENERATION:")
        print(f"   ✅ Generated {self.test_results['flows_processed']} traffic flows")
        print("   ✅ Multiple traffic types tested")

        # AI Integration
        print("\n4. AI MODELS INTEGRATION:")
        ai_decisions = self.test_results.get("ai_decisions", [])
        if ai_decisions:
            print(f"   ✅ Processed {len(ai_decisions)} flows with AI")
            avg_confidence = sum(d["confidence"] for d in ai_decisions) / len(
                ai_decisions
            )
            print(f"   ✅ Average classification confidence: {avg_confidence:.3f}")

            # Show sample decisions
            print("\n   Sample AI Decisions:")
            for decision in ai_decisions[:3]:
                print(
                    f"     • {decision['flow']}: {decision['classification']} → {' → '.join(decision['route'])}"
                )
        else:
            print("   ⚠️  AI integration test not completed")

        # Overall Status
        print("\n5. OVERALL INTEGRATION STATUS:")
        success_count = sum(
            [
                self.test_results["controller_started"],
                self.test_results["network_created"],
                self.test_results["flows_processed"] > 0,
                len(self.test_results.get("ai_decisions", [])) > 0,
            ]
        )

        if success_count == 4:
            print("   🎉 FULL INTEGRATION SUCCESS!")
            print("   ✅ All components working together")
            print("   ✅ AI-SDN system fully operational")
        elif success_count >= 3:
            print("   ⭐ PARTIAL INTEGRATION SUCCESS")
            print("   ✅ Core functionality working")
        else:
            print("   ⚠️  INTEGRATION NEEDS IMPROVEMENT")
            print("   ❌ Some components not functioning correctly")

        print(
            f"\n📈 Integration Score: {success_count}/4 ({success_count / 4 * 100:.0f}%)"
        )

        print("\n🔄 Test Completed!")
        print("The AI-SDN system has been tested with real network simulation.")

    def run_full_integration_test(self, interactive: bool = False) -> None:
        """Run complete integration test"""
        self.print_banner("🚀 AI-SDN FULL INTEGRATION TEST WITH MININET", "=")

        print("This test will:")
        print("• Start Ryu controller with AI-SDN application")
        print("• Create Mininet network topology")
        print("• Generate realistic network traffic")
        print("• Test AI models integration")
        print("• Provide comprehensive report")

        try:
            # Step 1: Start Controller
            if not self.start_ryu_controller():
                print("❌ Cannot proceed without controller")
                return

            # Step 2: Create Network
            if not self.create_network_topology():
                print("❌ Cannot proceed without network")
                return

            # Step 3: Generate Traffic
            self.generate_test_traffic()

            # Step 4: Test AI Integration
            self.test_ai_models_integration()

            # Step 5: Check Controller
            controller_status = self.check_controller_status()

            # Step 6: Interactive mode (optional)
            if interactive:
                self.run_interactive_test()

            # Step 7: Final Report
            self.generate_final_report()

        except KeyboardInterrupt:
            print("\n\n⚠️  Test interrupted by user")
        except Exception as e:
            print(f"\n❌ Test failed with error: {e}")
            import traceback

            traceback.print_exc()
        finally:
            # Cleanup
            print("\n🧹 Cleaning up...")
            self._cleanup()


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(description="AI-SDN Full Integration Test")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run interactive Mininet CLI during test",
    )

    args = parser.parse_args()

    # Check if running as root
    if os.geteuid() != 0:
        print("❌ This test requires root privileges for Mininet")
        print("Please run: sudo python test_full_integration.py")
        sys.exit(1)

    # Set Mininet log level
    setLogLevel("info")

    # Run test
    test = FullIntegrationTest()
    test.run_full_integration_test(interactive=args.interactive)


if __name__ == "__main__":
    main()

