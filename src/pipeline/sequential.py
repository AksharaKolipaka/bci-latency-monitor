
from time import perf_counter_ns

from src.pipeline.detection import detect_events
from src.pipeline.decoding import decode_events
from src.pipeline.output import generate_output


def process_batch(batch, batch_id, thresholds):
    """
    Process one neural data batch sequentially:

    Detection -> Decoding -> Output

    Record timing for each stage.
    """

    pipeline_start = perf_counter_ns()

    # Stage 1: Detection
    detection_start = perf_counter_ns()
    events = detect_events(batch, thresholds)
    detection_end = perf_counter_ns()

    # Stage 2: Decoding
    decoding_start = perf_counter_ns()
    decoded = decode_events(events)
    decoding_end = perf_counter_ns()

    # Stage 3: Output
    output_start = perf_counter_ns()
    result = generate_output(decoded, batch_id)
    output_end = perf_counter_ns()

    # Convert nanoseconds to milliseconds
    to_ms = lambda ns: ns / 1_000_000

    metrics = {
        "batch_id": batch_id,
        "channels": batch.shape[0],
        "samples": batch.shape[1],

        "detection_ms": to_ms(
            detection_end - detection_start
        ),

        "decoding_ms": to_ms(
            decoding_end - decoding_start
        ),

        "output_ms": to_ms(
            output_end - output_start
        ),

        "processing_ms": to_ms(
            output_end - pipeline_start
        ),
    }

    return result, metrics
