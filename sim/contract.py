"""Scalar model of the README's lane arithmetic, using only Python integers."""

NAN = 0x7FC000
INF = 0x7F8000
NAN_SCALE = 255
BIAS = 127
FRACTION_BITS = 15
MAX_EXPONENT = 255


def _pack(value: int, exponent: int) -> int:
    """Round value * 2**exponent to an FP24 word, flushing subnormal results."""
    if not value:
        return 0
    sign, magnitude = (value < 0) << 23, abs(value)
    shift = magnitude.bit_length() - (FRACTION_BITS + 1)
    if shift > 0:
        quotient, rest = divmod(magnitude, 1 << shift)
        half = 1 << (shift - 1)
        quotient += rest > half or (rest == half and quotient & 1)
    else:
        quotient = magnitude << -shift
    if quotient >> (FRACTION_BITS + 1):
        quotient, shift = quotient >> 1, shift + 1
    biased = exponent + shift + FRACTION_BITS + BIAS
    if biased <= 0:
        return 0
    if biased >= MAX_EXPONENT:
        return sign | INF
    return sign | biased << FRACTION_BITS | (quotient & 0x7FFF)


def _add(x: int, y: int) -> int:
    total, infinities = 0, set()
    for word in (x, y):
        sign, exponent, fraction = word >> 23, word >> 15 & 0xFF, word & 0x7FFF
        if exponent == MAX_EXPONENT:
            if fraction:
                return NAN
            infinities.add(word)
        elif exponent:
            magnitude = (fraction | 0x8000) << exponent
            total += -magnitude if sign else magnitude
    if infinities:
        return infinities.pop() if len(infinities) == 1 else NAN
    return _pack(total, -BIAS - FRACTION_BITS)


def lane(a: bytes, b: bytes, sa: int, sb: int, acc: int) -> int:
    """Return the FP24 word for one 32-element block added to the accumulator."""
    if NAN_SCALE in (sa, sb):
        return NAN
    signed_a, signed_b = memoryview(a).cast("b"), memoryview(b).cast("b")
    dot = sum(x * y for x, y in zip(signed_a, signed_b, strict=True))
    return _add(_pack(dot, sa + sb - 266), acc)
