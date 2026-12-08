"""Small workloads and a bounded three-worker harness, independent of baseline."""
import multiprocessing as mp
import queue
import threading
import time
import traceback

from src.pipeline.detection import detect_events
from src.pipeline.decoding import decode_events
from src.pipeline.output import generate_output
from experiments.runtime_measurement import derive_records, summarize


def operation(stage, value, batch_id, thresholds, workload, work_factor):
    if workload == "payload":
        # The complete array crosses each of the three input/interstage boundaries.
        return value if stage < 2 else {"batch_id": batch_id, "channels": value.shape[0],
                                        "samples": value.shape[1], "payload_bytes": value.nbytes}
    if workload == "passthrough":
        # Match the neural pipeline's array -> channel vector -> small dict path.
        if stage == 0:
            return thresholds
        if stage == 1:
            return {"label": "LOW_ACTIVITY", "active_channels": 0,
                    "fraction_active": 0., "total_events": 0}
        return {"batch_id": batch_id, "command": "NO_TRIGGER", "classification": "LOW_ACTIVITY",
                "active_channels": 0, "total_events": 0}
    if workload != "neural":
        raise ValueError("Unknown workload")
    # Artificial work scaling: repeatedly evaluate SAME input, retain last output.
    # No sleeps, signal modification, accuracy improvement, or implicit accumulation.
    for _ in range(work_factor):
        if stage == 0:
            result = detect_events(value, thresholds)
        elif stage == 1:
            result = decode_events(value)
        else:
            result = generate_output(value, batch_id)
    return result


def apply_stage(stage, envelope, thresholds):
    batch_id, value, timing, workload, work_factor, detailed = envelope
    prefix = ("detect", "decode", "output")[stage]
    if detailed:
        timing[prefix + "_start_ns"] = time.perf_counter_ns()
    value = operation(stage, value, batch_id, thresholds, workload, work_factor)
    if detailed:
        timing[prefix + "_end_ns"] = time.perf_counter_ns()
    return batch_id, value, timing, workload, work_factor, detailed


def receive_result(envelope, records, outputs):
    """Common application boundary: object available, BEFORE bookkeeping/analysis."""
    received = time.perf_counter_ns()
    batch_id, result, timing, *_ = envelope
    timing["collector_received_ns"] = received
    timing["batch_id"] = batch_id
    records.append(timing)
    outputs.append(result)


def worker(stage, input_q, output_q, ready_q, error_q, thresholds):
    try:
        ready_q.put((stage, time.perf_counter_ns()))
        while True:
            envelope = input_q.get()
            if envelope is None:
                break
            output_q.put(apply_stage(stage, envelope, thresholds))
    except BaseException:
        error_q.put(traceback.format_exc())
        raise


class Pipeline:
    """Reusable benchmark workers, not a job engine. Each run is fully drained."""
    def __init__(self, architecture, thresholds, queue_size=8, timeout=120):
        if architecture not in ("sequential", "multiprocessing") or queue_size < 1 or timeout <= 0:
            raise ValueError("Invalid pipeline configuration")
        self.architecture = architecture
        self.thresholds = thresholds
        self.timeout = timeout
        self.workers = []
        self.queues = []
        started = time.perf_counter_ns()
        self.startup = {"startup_started_ns": started, "worker_ready": []}
        try:
            if architecture == "multiprocessing":
                ctx = mp.get_context("spawn")
                self.queues = [ctx.Queue(maxsize=queue_size) for _ in range(4)]
                self.ready_q, self.error_q = ctx.Queue(), ctx.Queue()
                for stage in range(3):
                    p = ctx.Process(target=worker, args=(stage, self.queues[stage], self.queues[stage+1],
                                                        self.ready_q, self.error_q, thresholds))
                    self.workers.append(p)
                    p.start()
                deadline = time.monotonic() + timeout
                for _ in range(3):
                    while True:
                        self.check(deadline)
                        try:
                            stage, ready_ns = self.ready_q.get(timeout=.1)
                            receipt = time.perf_counter_ns()
                            if not started <= ready_ns <= receipt:
                                raise ValueError("Cross-process readiness clock order failed")
                            self.startup["worker_ready"].append({"stage": stage, "worker_ns": ready_ns,
                                                                "parent_received_ns": receipt})
                            break
                        except queue.Empty:
                            continue
                if sorted(x["stage"] for x in self.startup["worker_ready"]) != [0, 1, 2]:
                    raise ValueError("Duplicate/missing worker readiness")
            self.startup["ready_ns"] = time.perf_counter_ns()
            self.startup["startup_ms"] = (self.startup["ready_ns"] - started) / 1e6
        except BaseException:
            self.close()
            raise

    def check(self, deadline):
        if time.monotonic() > deadline:
            raise TimeoutError("Benchmark exceeded wall-clock limit")
        if self.workers:
            try:
                error = self.error_q.get_nowait()
            except queue.Empty:
                error = None
            if error:
                raise RuntimeError(error)
            if any(p.exitcode is not None for p in self.workers):
                raise RuntimeError("Benchmark worker exited unexpectedly")

    def put(self, value, deadline):
        while True:
            self.check(deadline)
            try:
                self.queues[0].put(value, timeout=.1)
                return
            except queue.Full:
                continue

    def run(self, batches, workload="neural", work_factor=1, interval_ns=0, detailed=True):
        if not batches or workload not in ("neural", "passthrough", "payload") or work_factor < 1 or interval_ns < 0:
            raise ValueError("Invalid benchmark workload")
        records, outputs, errors = [], [], []
        deadline = time.monotonic() + self.timeout
        stop = threading.Event()

        def collect():
            try:
                for _ in batches:
                    while not stop.is_set():
                        self.check(deadline)
                        try:
                            item = self.queues[3].get(timeout=.1)
                            receive_result(item, records, outputs)
                            break
                        except queue.Empty:
                            continue
            except BaseException as exc:
                errors.append(exc)

        collector = None
        if self.workers:
            collector = threading.Thread(target=collect, name="Stage2Collector", daemon=True)
            collector.start()
        # Same boundary for both: preloaded batches ready, warmed workers ready.
        start_ns = time.perf_counter_ns()
        try:
            for batch_id, batch in enumerate(batches):
                self.check(deadline)
                if errors:
                    raise errors[0]
                # Unpaced workloads are all logically released at the common start.
                scheduled_ns = start_ns + round(batch_id * interval_ns)
                remaining = scheduled_ns - time.perf_counter_ns()
                if remaining > 0:
                    time.sleep(remaining / 1e9)
                timing = {"scheduled_ns": scheduled_ns, "arrival_ns": time.perf_counter_ns()}
                envelope = (batch_id, batch, timing, workload, work_factor, detailed)
                if self.workers:
                    self.put(envelope, deadline)
                else:
                    for stage in range(3):
                        envelope = apply_stage(stage, envelope, self.thresholds)
                    receive_result(envelope, records, outputs)
            if collector:
                collector.join(max(0, deadline - time.monotonic()))
                if collector.is_alive():
                    raise TimeoutError("Result collection timed out")
                if errors:
                    raise errors[0]
            # Validation/units/summary outside measured completion interval.
            df = derive_records(records, len(batches), detailed)
            summary = summarize(df, start_ns)
            return df, outputs, summary
        finally:
            stop.set()
            if collector:
                collector.join(timeout=1)

    def close(self):
        # No sentinels in measured intervals; all measured results already drained.
        for p in self.workers:
            if p.is_alive():
                p.terminate()
        for p in self.workers:
            if p.pid is not None:
                p.join(timeout=2)
        queues = self.queues + [getattr(self, n, None) for n in ("ready_q", "error_q")]
        for q in queues:
            if q is not None:
                q.cancel_join_thread()
                q.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
