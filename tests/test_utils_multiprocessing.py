# !/usr/bin/env python3


# -------------------------------------------------------------------------------
# Name:       scalar_fields_XZ.py
# Purpose:    tests
#
# Author:    Luis Miguel Sanchez Brea
#
# Created:    2017
# Copyright:
# Licence:    GPL
# -------------------------------------------------------------------------------
import datetime
import os
import subprocess
import sys
import time

import numpy as np
import pytest
from diffractio import no_date
from diffractio.utils_multiprocessing import (auxiliar_multiprocessing,
                                              execute_multiprocessing)

if no_date is True:
    date = '0'
else:
    now = datetime.datetime.now()
    date = now.strftime("%Y-%m-%d_%H")

path_base = "tests_results"
path_class = "utils_math"

newpath = "{}_{}/{}/".format(path_base, date, path_class)

if not os.path.exists(newpath):
    os.makedirs(newpath)


def function_to_test(iterable, constant):
    return iterable**2 * constant


class Test_utils_math():
    def test_distance(self):

        dict_constants = {'x': 3, 'y': 4}
        N = 50000
        variable_process = np.linspace(0, 1, N)
        start = time.time()
        sc = auxiliar_multiprocessing()
        sc.execute_multiprocessing(function_to_test, variable_process, 1, 8)
        # print("{}".format(np.array(sc.result)))
        print("8 processes pool took {} seconds".format(time.time() - start))
        start = time.time()
        res = np.zeros(N)
        for ind, val in enumerate(variable_process):
            res[ind] = function_to_test(val, 1)
        print(
            "Single process pool took {} seconds".format(time.time() - start))

        assert True


def _square(value):
    return value**2


def test_execute_multiprocessing_parallel_equals_sequential():
    """Results keep the order of the parameters and match the sequential run."""
    parameters = list(range(50))

    sequential, _ = execute_multiprocessing(_square, parameters, 1)
    parallel, _ = execute_multiprocessing(_square, parameters, 3)

    assert parallel == sequential


# The function is defined in __main__ of a 'python -c' process, as in a
# notebook: workers cannot import it. 'forkserver' is the default start
# method from Python 3.14 on Linux; with it, the old Pool code hung forever.
_SCRIPT_FORKSERVER = """
import multiprocessing
multiprocessing.set_start_method('forkserver')
from diffractio.utils_multiprocessing import execute_multiprocessing

def double(x):
    return 2 * x

data, _ = execute_multiprocessing(double, list(range(8)), 2)
print(data)
"""

_SCRIPT_WORKER_CRASH = """
import os
from diffractio.utils_multiprocessing import execute_multiprocessing

def crash(x):
    os._exit(1)

try:
    execute_multiprocessing(crash, list(range(8)), 2)
except RuntimeError as error:
    print('RuntimeError:', error)
"""


def _run(script):
    return subprocess.run([sys.executable, '-c', script], capture_output=True,
                          text=True, timeout=120)


@pytest.mark.skipif(not sys.platform.startswith('linux'),
                    reason="functions defined in __main__ only reach workers with fork (Linux)")
def test_execute_multiprocessing_notebook_function_with_forkserver_default():
    result = _run(_SCRIPT_FORKSERVER)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == str([0, 2, 4, 6, 8, 10, 12, 14])


def test_execute_multiprocessing_worker_crash_raises_clear_error():
    """If a worker dies, a clear RuntimeError is raised instead of hanging."""
    result = _run(_SCRIPT_WORKER_CRASH)

    assert result.returncode == 0, result.stderr
    assert 'RuntimeError:' in result.stdout
