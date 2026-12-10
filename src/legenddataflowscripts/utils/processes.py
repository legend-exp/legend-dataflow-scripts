from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

# the function run by the forked processes, inherited from the parent
_task = None


def _run_task(item):
    """Run the inherited task on `item` (in a forked process)."""
    return _task(item)


def map_in_processes(func, items, n_processes=1):
    """Return ``[func(item) for item in items]``, computed in parallel processes.

    With ``n_processes > 1``, each item is processed in one of up to
    `n_processes` forked processes. The processes inherit the memory of the
    calling process, so `func` can use data loaded before (no copy is made
    until it is modified). Only `items` and the return values are pickled, so
    they must be picklable. Changes that `func` makes to existing objects
    (e.g. a new column in a data frame) stay in its process: return everything
    that is needed. A process can handle several items one after the other,
    so the result for one item must not depend on changes made for another.

    With ``n_processes <= 1`` (the default), the items are processed one after
    the other in the calling process.
    """
    items = list(items)
    if n_processes <= 1 or len(items) <= 1:
        return [func(item) for item in items]

    global _task  # noqa: PLW0603
    _task = func
    try:
        with ProcessPoolExecutor(
            max_workers=min(n_processes, len(items)),
            mp_context=multiprocessing.get_context("fork"),
        ) as pool:
            return list(pool.map(_run_task, items))
    finally:
        _task = None
