"""utils_benchmark.benchmark_threads: times of the algorithms with one thread and with several threads."""

import os

import pytest

from diffractio import backend
from diffractio.utils_benchmark import CASES, benchmark_threads


def test_all_cases_run_small():
    results = benchmark_threads(num_threads=(1, 2), size=0.25, repeats=1, verbose=False)
    assert set(results) == set(CASES)
    for times in results.values():
        assert set(times) == {1, 2}
        assert all(t > 0 for t in times.values())


def test_selected_cases_and_all_processors():
    results = benchmark_threads(cases=["RS_XY", "WPM_XZ"], num_threads=(1, None), size=0.25, repeats=1, verbose=False)
    assert list(results) == ["RS_XY", "WPM_XZ"]
    assert set(results["RS_XY"]) == {1, os.cpu_count()}


def test_num_threads_of_fft_restored():
    before = backend.num_threads
    benchmark_threads(cases=["CZT_XY"], num_threads=(1, 2), size=0.25, repeats=1, verbose=False)
    assert backend.num_threads == before


def test_table_printed(capsys):
    benchmark_threads(cases=["RS_XZ"], num_threads=(1, 2), size=0.25, repeats=1, verbose=True)
    out = capsys.readouterr().out
    assert "RS_XZ" in out and "speedup" in out


def test_unknown_case():
    with pytest.raises(ValueError, match="unknown case"):
        benchmark_threads(cases=["FFT_4D"], verbose=False)
