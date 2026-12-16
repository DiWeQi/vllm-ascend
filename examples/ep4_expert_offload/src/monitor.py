"""Sample read-only metrics for the current offline run, stop with its parent."""

import csv
import re
import subprocess
import sys
import time
from pathlib import Path

pid, run = sys.argv[1:]
mem = Path("/sys/fs/cgroup/memory")
with (Path(run) / "monitor.csv").open("x") as f:
    writer = csv.writer(f)
    writer.writerow(["unix", "cgroup_gib", "rss_gib", "cache_gib", "hbm0_mib", "hbm1_mib", "hbm2_mib", "hbm4_mib"])
    while Path(f"/proc/{pid}").exists():
        stat = dict(line.split() for line in (mem / "memory.stat").read_text().splitlines())

        def gib(x):
            return round(int(x) / 2**30, 3)

        hbm = []
        try:
            data = subprocess.check_output(["npu-smi", "info"], timeout=10, text=True)
            hbm = re.findall(r"(\d+)\s*/\s*65536\s*\|", data)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass
        writer.writerow(
            [
                round(time.time(), 1),
                gib((mem / "memory.usage_in_bytes").read_text()),
                gib(stat["total_rss"]),
                gib(stat["total_cache"]),
                *hbm,
            ]
        )
        f.flush()
        time.sleep(6)
