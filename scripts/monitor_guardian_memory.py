"""Supplement Windows venv-launcher RSS with actual worker process memory."""
import csv
import datetime
import json
from pathlib import Path
import time
import psutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/guardian_neural"


def main():
    with (OUT / "process_tree_memory.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["utc", "stage", "protocol", "mode", "pid", "rss_mib", "peak_working_set_mib"])
        writer.writeheader()
        while True:
            state = json.loads((OUT / "execution_status.json").read_text())
            workers = {}
            for process in psutil.process_iter(["pid", "cmdline"]):
                try:
                    arguments = process.info["cmdline"] or []
                    if not any(str(a).endswith("run_guardian_neural.py") for a in arguments) or "--stage" not in arguments:
                        continue
                    stage = arguments[arguments.index("--stage")+1]
                    protocol = arguments[arguments.index("--protocol")+1]
                    mode = arguments[arguments.index("--mode")+1]
                    memory = process.memory_info()
                    key = (stage, protocol, mode)
                    row = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), stage=stage,
                        protocol=protocol, mode=mode, pid=process.pid, rss_mib=memory.rss/2**20,
                        peak_working_set_mib=getattr(memory, "peak_wset", memory.rss)/2**20)
                    if key not in workers or row["rss_mib"] > workers[key]["rss_mib"]:
                        workers[key] = row
                except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
                    continue
            writer.writerows(workers.values())
            handle.flush()
            if state["status"] in ["completed", "failed"]:
                break
            time.sleep(1)


if __name__ == "__main__":
    main()
