"""Мягкое декодирование LDPC методом суммы произведений."""
import ctypes
from functools import lru_cache
from pathlib import Path
import warnings

import numpy as np

from .matrices import get_code


@lru_cache(maxsize=1)
def _native_decoder():
    library = ctypes.CDLL(str(Path(__file__).with_name("decode_soft.dll")))
    function = library.decode_sum_product
    byte_matrix = np.ctypeslib.ndpointer(np.uint8, ndim=2, flags="C_CONTIGUOUS")
    byte_vector = np.ctypeslib.ndpointer(np.uint8, ndim=1, flags="C_CONTIGUOUS")
    llr_vector = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    function.argtypes = [byte_matrix, ctypes.c_int, ctypes.c_int, llr_vector, byte_vector]
    function.restype = ctypes.c_int
    return function


def decode(llr, k=256):
    H, _, info = get_code(k)
    channel = np.array(llr, dtype=np.float64, copy=True)
    rows, cols = H.shape
    if channel.shape != (cols,) or not np.isfinite(channel).all():
        raise ValueError(f"Ожидается {cols} конечных значений LLR.")
    channel[:32] = 0
    word = np.empty(cols, dtype=np.uint8)
    if _native_decoder()(H, rows, cols, channel, word):
        raise RuntimeError("Ошибка декодера LDPC.")
    if np.any((H @ word) % 2):
        warnings.warn("После 50 итераций синдром ненулевой.", stacklevel=2)
    return word[info]
