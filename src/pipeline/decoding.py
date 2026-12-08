
import numpy as np


def decode_events(event_counts, active_fraction=0.10):
    """
    Convert per-channel event counts into a
    simple neural activity classification.
    """

    active_channels = np.count_nonzero(event_counts > 0)

    total_channels = len(event_counts)

    if total_channels == 0:
        raise ValueError("No channels provided")

    fraction_active = active_channels / total_channels

    label = (
        "HIGH_ACTIVITY"
        if fraction_active >= active_fraction
        else "LOW_ACTIVITY"
    )

    return {
        "label": label,
        "active_channels": int(active_channels),
        "fraction_active": float(fraction_active),
        "total_events": int(np.sum(event_counts)),
    }
