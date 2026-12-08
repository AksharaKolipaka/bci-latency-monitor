"""Private subprocess entry point; numerical imports follow native thread limits."""
import os
for _key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_key]="1"

import signal
import sys
import threading
import traceback
from pathlib import Path

from .errors import ExperimentError
from .storage import atomic_json, read_json


def main():
    path=Path(sys.argv[1])
    finished=threading.Event()
    timeout=read_json(path/"config.json")["wall_timeout_seconds"]

    def watchdog():
        if not finished.wait(timeout) and os.getpid()==os.getpgrp():
            # Dedicated session only: bounds orphaned work even if supervisor dies.
            os.killpg(os.getpgrp(),signal.SIGKILL)

    threading.Thread(target=watchdog,daemon=True,name="JobWallClockWatchdog").start()
    try:
        from .engine import execute_in_worker
        execute_in_worker(path)
    except BaseException as exc:
        error=exc.to_dict() if isinstance(exc,ExperimentError) else {"code":"execution_failed","message":str(exc),"details":{"type":type(exc).__name__}}
        atomic_json(path/"error.json",error)
        (path/"traceback.log").write_text(traceback.format_exc())
        return 1
    finally:
        finished.set()
    return 0


if __name__=="__main__":
    sys.exit(main())
