import time
from contextlib import contextmanager


class Steps:
    """Wall-clock seconds of the named steps of one run, on one GPU."""

    def __init__(self):
        self.records = []

    @contextmanager
    def step(self, name):
        _sync()
        start = time.perf_counter()
        yield
        _sync()
        self.records.append({"name": name, "seconds": time.perf_counter() - start})

    def add(self, name, seconds):
        self.records.append({"name": name, "seconds": float(seconds)})


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def peak_gpu_mb():
    import torch
    return torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0.0


def count_weights(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
