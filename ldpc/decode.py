"""Soft-input LDPC decoding using sum-product updates over the parity checks."""
import warnings

import numpy as np

from .matrices import H, INFO


CHECK, BIT = np.nonzero(H)


def decode(llr):
    channel = np.array(llr, dtype=np.float64, copy=True)
    if channel.shape != (512,) or not np.isfinite(channel).all():
        raise ValueError("Ожидалось 512 LLR.")
    channel[:32] = 0

    outgoing = channel[BIT]
    limit = np.nextafter(1.0, 0.0)
    for _ in range(50):
        factors = np.tanh(outgoing / 2)
        zero = factors == 0
        zero_count = np.bincount(CHECK[zero], minlength=len(H))
        nonzero = np.where(zero, 1.0, factors)
        product = np.ones(len(H))
        np.multiply.at(product, CHECK, nonzero)
        others = np.where(zero_count[CHECK] == zero.astype(int),
                          product[CHECK] / nonzero, 0.0)
        incoming = 2 * np.arctanh(np.clip(others, -limit, limit))

        total = channel + np.bincount(BIT, weights=incoming, minlength=len(channel))
        word = (total < 0).astype(np.uint8)
        if not np.any((H @ word) % 2):
            return word[INFO]
        outgoing = total[BIT] - incoming

    warnings.warn("Возврат ориентировочного значения.", stacklevel=2)
    return word[INFO]
