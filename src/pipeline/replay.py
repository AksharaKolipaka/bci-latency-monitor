
import time


def replay_batches(signals, sampling_rate, batch_samples,
                   max_seconds=None):
    """
    Yield neural data batches at their original
    recording rate.

    Each batch includes:
        batch_id
        data
        scheduled release time
        actual arrival time

    Timestamps use perf_counter_ns().
    """

    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive")

    if batch_samples <= 0:
        raise ValueError("Batch size must be positive")

    total_samples = signals.shape[1]

    if max_seconds is not None:
        if max_seconds <= 0:
            raise ValueError("Duration must be positive")
        total_samples = min(
            total_samples,
            int(max_seconds * sampling_rate)
        )

    num_batches = total_samples // batch_samples

    # Time zero for the replay
    replay_start_ns = time.perf_counter_ns()

    for batch_id in range(num_batches):

        start = batch_id * batch_samples
        end = start + batch_samples

        # Fixed absolute schedule, avoiding drift
        scheduled_ns = replay_start_ns + round(
            batch_id * batch_samples
            * 1_000_000_000 / sampling_rate
        )

        # Sleep until the planned release time
        remaining_ns = (
            scheduled_ns - time.perf_counter_ns()
        )

        if remaining_ns > 0:
            time.sleep(remaining_ns / 1_000_000_000)

        arrival_ns = time.perf_counter_ns()

        batch = signals[:, start:end]

        yield {
            "batch_id": batch_id,
            "data": batch,
            "scheduled_ns": scheduled_ns,
            "arrival_ns": arrival_ns,
        }
