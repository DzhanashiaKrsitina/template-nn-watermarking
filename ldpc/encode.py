from .matrices import _bits, get_code


def encode(message, k=256):
    """Кодирует k информационных битов."""
    _, G, _ = get_code(k)
    return (_bits(message, k) @ G) % 2
