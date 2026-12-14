"""Print a shareable Linux/WSL2 hardware snapshot as JSON."""

import csv
import json
import os
import shutil
import subprocess


def nvidia_gpus():
    """Return null if the driver or its query tool is unavailable."""
    try:
        result = subprocess.run(
            [
                shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        rows = csv.reader(result.stdout.splitlines(), skipinitialspace=True)
        return [
            {
                "name": name,
                "driver_version": driver,
                "vram_total_mib": int(total),
                "vram_free_mib": int(free),
            }
            for name, driver, total, free in rows
        ]
    except (OSError, subprocess.SubprocessError, csv.Error, ValueError):
        return None


def snapshot():
    system = os.uname()
    ram_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return {
        "platform": "WSL2" if "wsl2" in system.release.lower() else system.sysname,
        "architecture": system.machine,
        "logical_cpus": os.cpu_count(),
        "ram_total_gib": round(ram_bytes / 2**30, 2),
        "disk_free_gib": round(shutil.disk_usage(".").free / 2**30, 1),
        "nvidia_gpus": nvidia_gpus(),
    }


if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=2))
