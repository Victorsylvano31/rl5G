#!/usr/bin/env python3
"""Parse the scenario's text FlowMonitor report and aggregate by UE IP."""
import argparse
import re
from collections import defaultdict
from pathlib import Path

FLOW = re.compile(r"^Flow\s+(\d+)\s+\(([^ ]+) -> ([^:]+):(\d+)\) proto")


def parse(path, duration_s=9.6):
    text = Path(path).read_text(errors="replace")
    flows = []
    current = None
    for line in text.splitlines():
        m = FLOW.match(line)
        if m:
            if current:
                flows.append(current)
            current = {"id": int(m.group(1)), "dst": m.group(3), "port": int(m.group(4))}
            continue
        if current:
            for label, key in (("Rx Bytes", "rx_bytes"), ("Rx Packets", "rx_packets"), ("Mean delay", "delay_ms")):
                m = re.search(rf"^\s*{label}:\s*([0-9.]+)", line)
                if m:
                    current[key] = float(m.group(1))
    if current:
        flows.append(current)
    by_ue = defaultdict(lambda: {"bytes": 0, "packets": 0, "delay_weighted": 0.0})
    for f in flows:
        row = by_ue[f["dst"]]
        row["bytes"] += int(f.get("rx_bytes", 0))
        packets = int(f.get("rx_packets", 0))
        row["packets"] += packets
        row["delay_weighted"] += f.get("delay_ms", 0.0) * packets
    rows = {}
    for ue, x in sorted(by_ue.items()):
        rows[ue] = {"rx_bytes": x["bytes"], "throughput_mbps": x["bytes"] * 8 / duration_s / 1e6,
                    "mean_delay_ms": x["delay_weighted"] / x["packets"] if x["packets"] else 0.0,
                    "rx_packets": x["packets"]}
    rates = [x["throughput_mbps"] for x in rows.values()]
    jain = sum(r*r for r in rates) and sum(rates)**2 / (len(rates)*sum(r*r for r in rates)) if rates else 0.0
    return flows, rows, jain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--duration", type=float, default=9.6, help="simTime - udpAppStartTime, secondes")
    args = ap.parse_args()
    print("| run | UE destination | Rx bytes | Throughput (Mbit/s) | Jain | Mean delay (ms) |")
    print("|---|---|---:|---:|---:|---:|")
    for report in args.reports:
        _, rows, jain = parse(report, args.duration)
        for ue, x in rows.items():
            print(f"| {Path(report).name} | {ue} | {x['rx_bytes']} | {x['throughput_mbps']:.6f} | {jain:.6f} | {x['mean_delay_ms']:.6f} |")


if __name__ == "__main__":
    main()
