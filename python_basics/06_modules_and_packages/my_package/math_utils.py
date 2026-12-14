"""Math helper utilities inside `my_package`."""


def is_prime(n):
    """Return True if integer `n` is prime, else False."""
    if n < 2:
        return False
    for divisor in range(2, int(n ** 0.5) + 1):
        if n % divisor == 0:
            return False
    return True


def clamp(value, low, high):
    """Restrict `value` to the closed interval [low, high]."""
    return max(low, min(value, high))
