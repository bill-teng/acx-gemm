"""Compare to_int8 with the Python reference on blocks of 32 FP24 words."""

import random

import cocotb
import torch
from cocotb.triggers import Timer

from reference import NAN, NAN_SCALE, fp24_to_float, quantize

BLOCK = 32
BLOCKS_PER_KIND = 512
SIGN, INF = 0x800000, 0x7F8000
FRACTION_BITS = 15
HIDDEN = 1 << FRACTION_BITS
LARGEST_FINITE = NAN_SCALE - 1  # Exponent field
HALF = 0.5
CLAMPED = 127 + HALF  # In int8 units, the smallest magnitude that rounds to 128


def fp24(rng: random.Random, exponent: int, fraction: int | None = None) -> int:
    """A word of either sign with this exponent field."""
    if fraction is None:
        fraction = rng.randrange(HIDDEN)
    return rng.getrandbits(1) << 23 | exponent << FRACTION_BITS | fraction


def anywhere(rng: random.Random) -> list[int]:
    return [rng.randrange(1 << 24) for _ in range(BLOCK)]


def near(rng: random.Random, top: int) -> list[int]:
    """Words with exponents at or just below top, so that most bytes are not 0."""
    return [fp24(rng, max(top - rng.randrange(10), 0)) for _ in range(BLOCK)]


def close(rng: random.Random) -> list[int]:
    return near(rng, rng.randrange(1, NAN_SCALE))


def low(rng: random.Random) -> list[int]:
    return near(rng, rng.randrange(1, 4))


def high(rng: random.Random) -> list[int]:
    return near(rng, rng.randrange(LARGEST_FINITE - 2, NAN_SCALE))


def zeros(rng: random.Random) -> list[int]:
    """Zeros of both signs, in every other block with subnormals too."""
    subnormal = rng.getrandbits(1)
    return [fp24(rng, 0, rng.randrange(HIDDEN) * subnormal) for _ in range(BLOCK)]


def nonfinite(rng: random.Random) -> list[int]:
    block = close(rng)
    for i in rng.sample(range(BLOCK), rng.randrange(1, 4)):
        block[i] = rng.choice((INF, SIGN | INF, NAN, fp24(rng, NAN_SCALE)))
    return block


def ties(rng: random.Random) -> list[int]:
    """Words halfway between two int8 values, and one word that sets the scale."""
    top = rng.randrange(8, NAN_SCALE)
    block = [fp24(rng, top)]
    while len(block) < BLOCK:
        difference = rng.randrange(8)
        shift = 9 + difference
        # A significand with its hidden 1, whose bits below `shift` are exactly a half
        kept = rng.randrange(HIDDEN >> shift, HIDDEN << 1 >> shift)
        significand = kept << shift | 1 << (shift - 1)
        block.append(fp24(rng, top - difference, significand - HIDDEN))
    rng.shuffle(block)
    return block


def clamped(rng: random.Random) -> list[int]:
    """Some words at the top of the scale's range, which round to 128 or just below."""
    top = rng.randrange(1, NAN_SCALE)
    block = near(rng, top)
    for i in rng.sample(range(BLOCK), 8):
        block[i] = fp24(rng, top, rng.randrange(HIDDEN - 0x200, HIDDEN))
    return block


KINDS = (anywhere, close, low, high, zeros, nonfinite, ties, clamped)


def check_coverage(words: torch.Tensor, scales: torch.Tensor) -> None:
    """Fail if the blocks no longer reach the edges of the rounding rule."""
    finite = scales != NAN_SCALE
    # The exact values in int8 units
    values = torch.ldexp(fp24_to_float(words).double(), 133 - scales.int())
    values = torch.where(finite, values, 0)
    magnitude = values.abs()
    tie = (magnitude.frac() == HALF) & (magnitude < CLAMPED)
    even = magnitude.floor() % 2 == 0
    hits = {
        "tie rounds down": tie & even,
        "tie rounds up": tie & ~even,
        "clamps to 127": values >= CLAMPED,
        "clamps to -127": values <= -CLAMPED,
    }
    for name, hit in hits.items():
        assert hit.any(), name
    edges = {0, 1, LARGEST_FINITE, NAN_SCALE}
    assert edges <= set(scales.flatten().tolist()), "scales"


@cocotb.test()
async def compare(dut):
    rng = random.Random(817)
    words = torch.tensor(
        [kind(rng) for _ in range(BLOCKS_PER_KIND) for kind in KINDS],
        dtype=torch.int32,
    )
    data, scales = quantize(fp24_to_float(words))
    # The hardware takes the largest exponent field as the scale.
    largest = (words >> FRACTION_BITS & NAN_SCALE).amax(dim=1, keepdim=True)
    assert torch.equal(scales, largest.to(torch.uint8))
    check_coverage(words, scales)
    for i, (block, scale, want) in enumerate(
        zip(words.tolist(), largest.flatten().tolist(), data.tolist(), strict=True)
    ):
        dut.scale.value = scale
        got = []
        for word in block:
            dut.word.value = word
            await Timer(1, unit="ns")
            got.append(int(dut.out.value))
        assert got == want, (i, scale, [hex(word) for word in block], got, want)
