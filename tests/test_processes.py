from __future__ import annotations

import os

import numpy as np
import pytest

from legenddataflowscripts.utils import map_in_processes


@pytest.mark.parametrize("n_processes", [1, 3])
def test_map_in_processes(n_processes):
    data = np.arange(10)  # loaded before, inherited by the processes

    def task(scale):
        return scale * data.sum(), os.getpid()

    out = map_in_processes(task, [1, 2, 3], n_processes)

    assert [res for res, _ in out] == [45, 90, 135]
    pids = {pid for _, pid in out}
    if n_processes == 1:
        assert pids == {os.getpid()}
    else:
        assert os.getpid() not in pids


def test_map_in_processes_changes_stay_in_process():
    data = {"a": 1}

    def task(key):
        data[key] = 2
        return key in data

    assert map_in_processes(task, ["b", "c"], 2) == [True, True]
    assert data == {"a": 1}
