from .matrices import G, _bits


def encode(message):
    """Encode 256 bits into a 512-bit NumPy array in the original H column order."""
    return (_bits(message, 256) @ G) % 2
