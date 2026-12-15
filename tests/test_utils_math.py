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
import sys

import numpy as np
from diffractio import eps, no_date
from diffractio.utils_math import amplitude2phase, binarize, distance, nearest, nearest2, normalize
from diffractio.utils_tests import comparison

if no_date is True:
    date = "0"
else:
    now = datetime.datetime.now()
    date = now.strftime("%Y-%m-%d_%H")

path_base = "tests_results"
path_class = "utils_math"

newpath = "{}_{}/{}/".format(path_base, date, path_class)

if not os.path.exists(newpath):
    os.makedirs(newpath, exist_ok=True)


class Test_utils_math:
    def test_distance(self):
        func_name = sys._getframe().f_code.co_name

        solution = 1.0
        x1 = np.array([0, 1, 1])
        x2 = np.array([0, 0, 1])
        proposal = distance(x1, x2)
        assert comparison(proposal, solution, eps), func_name

        solution = np.sqrt(3)
        x1 = np.array([0, 0, 0])
        x2 = np.array([1, 1, 1])
        proposal = distance(x1, x2)
        assert comparison(proposal, solution, eps), func_name

        solution = np.sqrt(2)
        x1 = np.array([0, 0, 1j])
        x2 = np.array([0, 0, 1])
        proposal = distance(x1, x2)
        assert comparison(proposal, solution, eps), func_name

    def test_nearest(self):
        func_name = sys._getframe().f_code.co_name

        solution = 10
        x = np.linspace(0, 10, 21)
        x0 = 5
        proposal, _, _ = nearest(x, x0)
        assert comparison(proposal, solution, eps), func_name

    def test_nearest2(self):
        func_name = sys._getframe().f_code.co_name

        x = np.linspace(0, 10, 11)

        solution = x
        proposal, _, _ = nearest2(x, x)
        assert comparison(proposal, solution, eps), func_name

    def test_nearest_one_element_array(self):
        """A number given as a one-element array or numpy scalar (B32)."""
        x = np.linspace(0, 10, 21)
        for x0 in (np.array([5.2]), np.array([[5.2]]), np.float64(5.2), 5):
            index, value, dist = nearest(x, x0)
            assert index == 10 and value == 5.0
            assert np.isclose(dist, abs(5.0 - float(np.ravel(x0)[0])))

    def test_nearest2_column_and_matrix(self):
        """numbers with any shape are taken element by element (B32, B06)."""
        x = np.linspace(0, 10, 11)

        column = np.array([[1.2], [7.6], [3.4]])
        i_mins, values, distances = nearest2(x, column)
        assert np.array_equal(i_mins, [1, 8, 3])
        assert np.allclose(values, [1, 8, 3])
        assert np.allclose(distances, [0.2, 0.4, 0.4])

        n_layers = np.array([1.0, 1.5, 2.0])
        refractive_index = np.array([[1.1, 1.4], [1.9, 1.0], [1.6, 2.2]])
        i_mins, _, _ = nearest2(n_layers, refractive_index)
        assert np.array_equal(i_mins, [0, 1, 2, 0, 1, 2])

    def test_nearest_points(self):
        """vector with shape (M, D) is a list of points: euclidean distance."""
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])
        index, value, dist = nearest(points, np.array([0.9, 0.2]))
        assert index == 1
        assert np.array_equal(value, [1.0, 0.0])
        assert np.isclose(dist, np.hypot(0.1, 0.2))

        points3 = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 0.0, 5.0]])
        index, _, _ = nearest(points3, np.array([1.8, 0.1, 4.0]))
        assert index == 2

    def test_nearest2_points(self):
        """Each row of numbers is a point when vector has shape (M, D)."""
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])
        targets = np.array([[0.9, 0.2], [2.5, 2.9], [0.1, 1.5]])
        i_mins, values, distances = nearest2(points, targets)
        assert np.array_equal(i_mins, [1, 3, 2])
        assert np.array_equal(values, points[[1, 3, 2]])
        assert np.allclose(distances, np.linalg.norm(points[[1, 3, 2]] - targets, axis=1))

        points3 = np.random.default_rng(0).uniform(-1, 1, (50, 3))
        targets3 = points3[[7, 0, 42]] + 1e-3
        i_mins, _, _ = nearest2(points3, targets3)
        assert np.array_equal(i_mins, [7, 0, 42])

    def test_nearest2_complex(self):
        """Complex refractive indexes: nearest in the complex plane."""
        n_layers = np.array([1.0, 1.5 + 0.1j, 2.0])
        i_mins, _, _ = nearest2(n_layers, np.array([1.45 + 0.05j, 1.9]))
        assert np.array_equal(i_mins, [1, 2])

    def test_meshgrid(self):
        func_name = sys._getframe().f_code.co_name

        solution = np.array([[0, 1], [0, 1], [0, 1]])
        x, y = [0, 1], [2, 3, 4]
        X, Y = np.meshgrid(x, y)
        print(X)
        print(solution)
        proposal = X
        assert comparison(proposal, solution, eps), func_name

    def test_binarize(self):
        func_name = sys._getframe().f_code.co_name

        solution = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        vector = np.linspace(0, 1, 6)
        proposal = binarize(vector, min_value=0, max_value=1)
        assert comparison(proposal, solution, eps), func_name

        solution = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
        vector = np.linspace(-1, 1, 6)
        proposal = binarize(vector, min_value=-1, max_value=1)
        assert comparison(proposal, solution, eps), func_name

    def test_normalize(self):
        func_name = sys._getframe().f_code.co_name

        solution = np.array([1, 1]) / np.sqrt(2)
        v = np.array([1, 1])
        proposal = normalize(v, 2)
        assert comparison(proposal, solution, eps), func_name

        solution = np.array([1 + 1j, 0]) / np.sqrt(2)
        v = np.array([1 + 1j, 0])
        proposal = normalize(v, 2)
        assert comparison(proposal, solution, eps), func_name
