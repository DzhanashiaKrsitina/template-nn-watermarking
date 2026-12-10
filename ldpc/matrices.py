from pathlib import Path

import numpy as np
from scipy.io import loadmat


def _load_codes():
    data = loadmat(Path(__file__).with_name("ldpc_codes.mat"), squeeze_me=True)
    return {
        int(k): (np.ascontiguousarray(data[f"H_{k}"], dtype=np.uint8),
                 data[f"G_{k}"], data[f"info_{k}"])
        for k in data["information_lengths"]
    }


_CODES = _load_codes()


def get_code(k):
    if not isinstance(k, (int, np.integer)) or k not in _CODES:
        lengths = ", ".join(map(str, _CODES))
        raise ValueError(f"Допустимые значения k: {lengths}.")
    return _CODES[k]


def _bits(values, length):
    values = np.asarray(values)
    if values.shape != (length,) or not np.all((values == 0) | (values == 1)):
        raise ValueError(f"Ожидается одномерная последовательность из {length} бит.")
    return values.astype(np.uint8)
