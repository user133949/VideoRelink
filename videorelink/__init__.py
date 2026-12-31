"""VideoReLink pipeline package."""

def run_pipeline(*args, **kwargs):
    # Load the pipeline module when execution is requested.
    from .pipeline import run_pipeline as _run_pipeline
    return _run_pipeline(*args, **kwargs)

__all__ = ["run_pipeline"]
