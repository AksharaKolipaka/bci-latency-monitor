
def generate_output(decoded, batch_id):
    """
    Produce a simulated BCI output command.

    No real hardware is controlled.
    """

    command = (
        "SIMULATED_TRIGGER"
        if decoded["label"] == "HIGH_ACTIVITY"
        else "NO_TRIGGER"
    )

    return {
        "batch_id": batch_id,
        "command": command,
        "classification": decoded["label"],
        "active_channels": decoded["active_channels"],
        "total_events": decoded["total_events"],
    }
