"""Where the bytes of C are in memory, and which engine of an array writes them."""

import torch
from memory import BEAT_BYTES

from reference import fp24_to_float, quantize

# Formats of C
FP24, MXINT8 = 0, 1
FP24_BYTES = 3
# The log2 of the columns of C that one engine takes together
UNIT_BITS = {FP24: 0, MXINT8: 5}


def share(
    m: int, n: int, engine: int, engines: int, unit_bits: int
) -> tuple[range, range]:
    """Rows and columns of C that one engine of an array computes."""
    # Neighbouring units of 2**unit_bits columns. The first engines have one more if need be.
    least, more = divmod(-(-n >> unit_bits), engines)
    first = engine * least + min(engine, more)
    last = first + least + (engine < more)
    return range(m), range(min(first << unit_bits, n), min(last << unit_bits, n))


def write_beats(rows: range, cols: range, n: int, output: int) -> int:
    """Write beats of the engine that computes these rows and columns of a job's C."""
    if output == MXINT8:
        # The 32 bytes of each block, and then its scale
        return 2 * len(rows) * -(-len(cols) // 32)
    # A value that crosses a beat boundary needs a second write. C starts on a boundary.
    return sum(
        1 + (FP24_BYTES * (row * n + col) % BEAT_BYTES > BEAT_BYTES - FP24_BYTES)
        for row in rows
        for col in cols
    )


def c_image(words, m, n, output):
    """Return the bytes of C from c_base, and a 1 for each byte that must be written.

    `words` are the FP24 values of an M x N C, and `output` is the format of the job. MXINT8
    lays out C as A is laid out, with K = N. The padding of a row's last block is written,
    and the bytes behind its scales are not.
    """
    if output == FP24:
        data = b"".join(word.to_bytes(FP24_BYTES, "little") for word in words)
        return data, bytes([1]) * len(data)
    values = torch.tensor(words, dtype=torch.int32).reshape(m, n)
    elements, scales = quantize(fp24_to_float(values))
    blocks = scales.size(-1)
    pad = -blocks % 32
    data = elements.numpy().tobytes()
    data_scales = torch.nn.functional.pad(scales, (0, pad)).numpy().tobytes()
    mask = bytes([1]) * len(data) + (bytes([1]) * blocks + bytes(pad)) * m
    return data + data_scales, mask
