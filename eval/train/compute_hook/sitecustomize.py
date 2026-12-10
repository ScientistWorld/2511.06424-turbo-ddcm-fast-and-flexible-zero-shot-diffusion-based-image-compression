"""Compute accounting for codecs run by the gym evaluator.

The evaluator prepends this directory to PYTHONPATH for every codec process
and sets GYM_COMPUTE_LOG. Python imports ``sitecustomize`` at start-up, so
every Python process the codec starts counts the floating-point operations of
the PyTorch operators it runs (the formulas of torch.utils.flop_counter:
matrix products, convolutions, attention) in every thread, and appends one
JSON line with its total to GYM_COMPUTE_LOG when it exits (also on
``os._exit``, e.g. forked worker processes, which log only their own work).
A codec whose Python processes never write this line (e.g. started with
``python -S`` / ``-I`` or with PYTHONPATH replaced) has unverifiable compute
and the evaluator scores the run as failed.
"""
import os

_LOG = os.environ.get("GYM_COMPUTE_LOG")
if _LOG:
    import atexit
    import json
    import threading

    _COUNTERS = []
    _STATE = {"err": None, "base": 0, "dumped_pid": None}

    try:
        import torch  # noqa: F401
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch.utils.flop_counter import flop_registry as _REGISTRY

        class _GymFlopCounter(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.flops = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs if kwargs else {}
                out = func(*args, **kwargs)
                rule = _REGISTRY.get(func._overloadpacket)
                if rule is not None:
                    self.flops += int(rule(*args, **kwargs, out_val=out))
                return out

        def _enter_counter():
            c = _GymFlopCounter()
            c.__enter__()
            _COUNTERS.append(c)
            return c

        _enter_counter()  # main thread

        _orig_bootstrap = threading.Thread._bootstrap_inner

        def _counted_bootstrap(self):
            try:
                c = _enter_counter()
            except Exception:
                c = None
            try:
                _orig_bootstrap(self)
            finally:
                if c is not None:
                    try:
                        c.__exit__(None, None, None)
                    except Exception:
                        pass

        threading.Thread._bootstrap_inner = _counted_bootstrap
    except Exception as exc:  # reported to the evaluator
        _STATE["err"] = repr(exc)

    def _total():
        return sum(c.flops for c in list(_COUNTERS))

    def _gym_dump_compute():
        if _STATE["dumped_pid"] == os.getpid():
            return
        _STATE["dumped_pid"] = os.getpid()
        rec = {"pid": os.getpid(), "flops": None, "error": _STATE["err"]}
        if _STATE["err"] is None:
            rec["flops"] = int(_total() - _STATE["base"])
        try:
            with open(_LOG, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError:
            pass

    def _after_fork_in_child():
        _STATE["base"] = _total()
        _STATE["dumped_pid"] = None

    os.register_at_fork(after_in_child=_after_fork_in_child)
    _orig_exit = os._exit

    def _logged_exit(code):
        try:
            _gym_dump_compute()
        finally:
            _orig_exit(code)

    os._exit = _logged_exit
    atexit.register(_gym_dump_compute)
