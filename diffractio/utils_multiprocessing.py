# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        utils_multiprocessing.py
# Purpose:     Utility functions for multiprocessing operations
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------

# flake8: noqa

import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import Pool

import numpy as np


from .utils_typing import npt, Any, NDArray,  NDArrayFloat, NDArrayComplex


# Funcion inversa a la anterior
def separate_from_iterable(iterable, shape=0):
    """This function does somehow the opposite of the previous one, it takes an iterable made of lists and separates each one in a different variable, reshaped with the desired shape
    """
    # Averiguar el numero de variables diferentes que habra
    N_var = len(iterable[0])
    # Make iterable array
    iterable = np.array(iterable)
    # Cambiar la forma de las variables
    variables = range(N_var)
    for indV in range(N_var):
        if shape == 0:
            variables[indV] = iterable[:, indV]
        else:
            variables[indV] = np.reshape(iterable[:, indV], shape)
    # Fin
    return variables


class auxiliar_multiprocessing():

    def __init__(self):
        pass

    # Method that executes the multiprocessing
    def execute_multiprocessing(self,
                                function,
                                var_iterable,
                                dict_constants=dict(),
                                Ncores=8):
        """_summary_

        Args:
            function (_type_): _description_
            var_iterable (_type_): _description_
            dict_constants (_type_, optional): _description_. Defaults to dict().
            Ncores (int, optional): num of cores. Defaults to 8.

        Returns:
            _type_: _description_
        """
        # Store data in object
        self.external_function = function
        self.dict_constants = dict_constants
        # Start multiprocessing if more than one core is required
        if Ncores > 1:
            pool = Pool(Ncores)
            print('Starting multiprocessing')
            result = pool.map(self.method_single_proc, var_iterable)
            print('Multiprocessing finished')
            pool.close()
            pool.join()
        # When only one core is asked, don't go to multiprocessing
        else:
            N = len(var_iterable)
            result = range(N)
            print('Starting process in only 1 core')
            for ind, elem in enumerate(var_iterable):
                result[ind] = function(elem, dict_constants)

        # Save and extract resultado
        self.resultado = result
        return result

    def method_single_proc(self, elem_iterable):
        # Method that is called in each iteration of the multiprocessing
        return self.external_function(elem_iterable, self.dict_constants)


def _get_context():
    """Start method for the worker processes.

    On Linux 'fork' is used explicitly, so functions defined in a notebook or in
    the main script are available in the workers. From Python 3.14 the default on
    Linux is 'forkserver', which cannot load those functions.

    Other systems keep their default ('spawn'): there the function must be defined
    in an importable module (a .py file).
    """
    if sys.platform.startswith('linux'):
        return multiprocessing.get_context('fork')
    return multiprocessing.get_context()


def execute_multiprocessing(__function_process__,
                            dict_Parameters,
                            num_processors,
                            verbose: bool = False):
    """Executes multiprocessing reading a dictionary.

    Args:
        __function_process__ function tu process, it only accepts a dictionary
        dict_Parameters, dictionary / array with Args:
        num_processors, if 1 no multiprocessing is used
        verbose, prints processing time

    Returns:
        data: reults of multiprocessing
        processing time

    Examples:
        def __function_process__(xd):
            x = xd['x']
            y = xd['y']
            # grt = copy.deepcopy(grating)
            suma = x + y
            return dict(sumas=suma, ij=xd['ij'])

        def creation_dictionary_multiprocessing():
            # create Args: for multiprocessing
            t1 = time.time()
            X = np.linspace(1, 2, 10)
            Y = np.linspace(1, 2, 1000)
            dict_Parameters = []
            ij = 0
            for i, x in enumerate(X):
                for j, y in enumerate(Y):
                    dict_Parameters.append(dict(x=x, y=y, ij=[ij]))
                    ij += 1
            t2 = time.time()
            print("time creation dictionary = {}".format(t2 - t1))
            return dict_Parameters
    """
    t1 = time.time()
    if num_processors == 1 or len(dict_Parameters) < 2:
        data_pool = [__function_process__(xd) for xd in dict_Parameters]
    else:
        # Same chunking as multiprocessing.Pool.map: fewer messages for many small tasks.
        chunksize = max(1, len(dict_Parameters) // (4 * num_processors))
        try:
            with ProcessPoolExecutor(max_workers=num_processors,
                                     mp_context=_get_context()) as executor:
                data_pool = list(executor.map(__function_process__, dict_Parameters,
                                              chunksize=chunksize))
        except BrokenProcessPool as error:
            # multiprocessing.Pool hangs forever in this case.
            raise RuntimeError(
                "A worker process stopped unexpectedly (for example, out of memory, "
                "or the function could not be loaded in the worker). If the function "
                "is defined in a notebook, define it in a .py module and import it, "
                "or use num_processors=1.") from error
    t2 = time.time()
    if verbose is True:
        print("num_proc: {}, time={}".format(num_processors, t2 - t1))
    return data_pool, t2 - t1
