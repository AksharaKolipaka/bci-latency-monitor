
import numpy as np


def detect_events(batch, thresholds):
    """
    Detect LFP amplitude excursions independently
    for each recording channel.

    Parameters
    ----------
    batch : np.ndarray
        Shape (channels, samples).
    thresholds : np.ndarray
        Baseline thresholds, one per channel.

    Returns
    -------
    np.ndarray
        Event counts per channel.
    """

    if batch.ndim != 2:
        raise ValueError("Expected (channels, samples)")

    thresholds = np.asarray(thresholds)

    if thresholds.shape != (batch.shape[0],):
        raise ValueError("Threshold count does not match channels")

    # Each True value marks a threshold excursion.
    above = np.abs(batch) > thresholds[:, None]

    # Count only the beginning of each excursion.
    starts = above[:, 0].astype(np.int32)

    if batch.shape[1] > 1:
        crossings = above[:, 1:] & ~above[:, :-1]
        starts += crossings.sum(axis=1)

    return starts


def calibrate_thresholds(signals, scale=3.0):
    """
    Calibrate one amplitude threshold per channel
    using an initial baseline segment.

    This is done once before benchmarking.
    """

    median = np.median(signals, axis=1)

    deviations = np.abs(signals - median[:, None])

    mad = np.median(deviations, axis=1)

    # Robust estimate of standard deviation
    noise = 1.4826 * mad

    return np.maximum(
        scale * noise,
        np.finfo(np.float32).eps
    ).astype(np.float32)
