from pathlib import Path

import numpy as np


with np.load(Path(__file__).with_name("matrices.npz")) as data:
    G = data["G"]
    H = data["H"]
    INFO = data["info"]

def _bits(values, length):
    values = np.asarray(values)
    if values.shape != (length,) or not np.all((values == 0) | (values == 1)):
        raise ValueError(f"Ожидалась одноразмерная последовательность из {length} бит.")
    return values.astype(np.uint8)
