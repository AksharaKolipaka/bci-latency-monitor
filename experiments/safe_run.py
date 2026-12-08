
from pathlib import Path
from datetime import datetime
import argparse
import os
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "results" / "safe_runs"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--duration", type=float, default=5
    )
    parser.add_argument(
        "--channels", type=int, default=93
    )
    parser.add_argument(
        "--batch-ms", type=float, default=5
    )
    parser.add_argument(
        "--timeout", type=float, default=45
    )

    args = parser.parse_args()

    if (
        args.duration <= 0
        or args.channels <= 0
        or args.batch_ms <= 0
        or args.timeout <= 0
    ):
        parser.error("All arguments must be positive")

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    log_path = LOG_DIR / f"{run_id}.log"

    command = [
        sys.executable,
        "-u",
        str(ROOT / "scripts" / "run_multiprocessing.py"),
        "--duration", str(args.duration),
        "--channels", str(args.channels),
        "--batch-ms", str(args.batch_ms),
    ]

    print("Starting protected multiprocessing run")
    print("Command:", " ".join(command))
    print("Timeout:", args.timeout, "seconds")
    print("Log:", log_path)

    # Start in a separate process group so we can
    # terminate the runner AND its worker processes.
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )

    started = time.monotonic()
    timed_out = False

    try:
        output, _ = process.communicate(
            timeout=args.timeout
        )
    except subprocess.TimeoutExpired:
        timed_out = True

        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

        try:
            output, _ = process.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

            output, _ = process.communicate()

    elapsed = time.monotonic() - started
    log_path.write_text(output or "")

    if output:
        print("\n--- Experiment output ---")
        print(output[-5000:])

    print(f"\nElapsed wall time: {elapsed:.2f}s")

    if timed_out:
        print("FAILED: Experiment exceeded timeout.")
        print("Process group termination requested.")
        print("Logs saved:", log_path)
        sys.exit(1)

    if process.returncode != 0:
        print(
            "FAILED: Runner returned exit code",
            process.returncode,
        )
        sys.exit(1)

    match = re.search(
        r"processed_batches:\s*(\d+)",
        output or "",
    )

    if not match:
        print("FAILED: No completed batch count found.")
        sys.exit(1)

    completed = int(match.group(1))

    if completed == 0:
        print("FAILED: No batches processed.")
        sys.exit(1)

    print("\nPROTECTED RUN SUCCEEDED")
    print("Completed batches:", completed)
    print("Logs saved:", log_path)


if __name__ == "__main__":
    main()
