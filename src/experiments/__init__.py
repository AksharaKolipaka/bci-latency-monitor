"""UI-independent local experiment API. Numerical imports are lazy."""
from .config import ExperimentConfig, validate_config
from .errors import ExperimentError
from .jobs import LocalJobRunner
from .storage import cancel_job, get_job_status


def run_experiment(*args,**kwargs):
    from .engine import run_experiment as implementation
    return implementation(*args,**kwargs)


def load_experiment(*args,**kwargs):
    from .results import load_experiment as implementation
    return implementation(*args,**kwargs)


def list_experiments(*args,**kwargs):
    from .results import list_experiments as implementation
    return implementation(*args,**kwargs)


def compare_experiments(*args,**kwargs):
    from .results import compare_experiments as implementation
    return implementation(*args,**kwargs)


def get_evidence(*args,**kwargs):
    from .evidence import get_evidence as implementation
    return implementation(*args,**kwargs)


def load_historical(*args,**kwargs):
    from .historical import load_historical as implementation
    return implementation(*args,**kwargs)


def list_historical(*args,**kwargs):
    from .historical import list_historical as implementation
    return implementation(*args,**kwargs)


def describe_study(*args,**kwargs):
    from .historical import describe_study as implementation
    return implementation(*args,**kwargs)
