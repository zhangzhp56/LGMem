"""Public LGMem package interface."""

__all__ = ["LGMemEngine", "run_lgmem"]
__version__ = "0.1.0"


def __getattr__(name):
    # Load the engine only when requested.
    if name == "LGMemEngine":
        from .engine import LGMemEngine

        return LGMemEngine
    if name == "run_lgmem":
        from .runner import run_lgmem

        return run_lgmem
    raise AttributeError(name)
