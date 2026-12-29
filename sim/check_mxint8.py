"""Compare the converter with the Python reference on blocks of 32 words of each format."""

import random
from dataclasses import dataclass

import cocotb
import torch
from cocotb.triggers import Timer

from reference import NAN_SCALE, fp24_to_float, quantize

BLOCK = 32
BLOCKS_PER_KIND = 64
HALF = 0.5
CLAMPED = 127 + HALF  # In int8 units, the smallest magnitude that rounds to 128


@dataclass(frozen=True)
class Format:
    code: int  # The value of Format in mxint8.x
    exponent_bits: int
    fraction_bits: int
    dtype: torch.dtype | None  # None for FP24, which PyTorch lacks
    scales: tuple[int, int]  # The smallest and largest scale of a normal finite block

    @property
    def width(self) -> int:
        return 1 + self.exponent_bits + self.fraction_bits

    @property
    def nan_exponent(self) -> int:
        return (1 << self.exponent_bits) - 1

    @property
    def hidden(self) -> int:
        return 1 << self.fraction_bits

    def word(self, rng: random.Random, exponent: int, fraction: int | None = None):
        """A word of either sign with this exponent field."""
        if fraction is None:
            fraction = rng.randrange(self.hidden)
        sign = rng.getrandbits(1) << (self.width - 1)
        return sign | exponent << self.fraction_bits | fraction

    def values(self, words: torch.Tensor) -> torch.Tensor:
        """The numbers that int64 words stand for."""
        if self.dtype is None:
            return fp24_to_float(words.int())
        signed = words - ((words >> (self.width - 1)) << self.width)
        integer = torch.int32 if self.dtype == torch.float32 else torch.int16
        return signed.to(integer).view(self.dtype)


FORMATS = {
    "FP24": Format(0, 8, 15, None, (1, 254)),
    "FP32": Format(1, 8, 23, torch.float32, (1, 254)),
    "BF16": Format(2, 8, 7, torch.bfloat16, (1, 254)),
    # 2^-24, the smallest subnormal, to 65504
    "FP16": Format(3, 5, 10, torch.float16, (103, 142)),
}


def anywhere(rng: random.Random, f: Format) -> list[int]:
    return [rng.randrange(1 << f.width) for _ in range(BLOCK)]


def near(rng: random.Random, f: Format, top: int) -> list[int]:
    """Words with exponents at or just below top, so that most bytes are not 0."""
    return [f.word(rng, max(top - rng.randrange(10), 0)) for _ in range(BLOCK)]


def close(rng: random.Random, f: Format) -> list[int]:
    return near(rng, f, rng.randrange(1, f.nan_exponent))


def low(rng: random.Random, f: Format) -> list[int]:
    return near(rng, f, rng.randrange(1, 4))


def high(rng: random.Random, f: Format) -> list[int]:
    return near(rng, f, rng.randrange(f.nan_exponent - 3, f.nan_exponent))


def zeros(rng: random.Random, f: Format) -> list[int]:
    """Zeros of both signs, in every other block with subnormals too."""
    subnormal = rng.getrandbits(1)
    return [f.word(rng, 0, rng.randrange(f.hidden) * subnormal) for _ in range(BLOCK)]


def subnormals(rng: random.Random, f: Format) -> list[int]:
    """Subnormals and zeros, with fractions of up to a random number of bits."""
    limit = 1 << rng.randrange(1, f.fraction_bits + 1)
    return [f.word(rng, 0, rng.randrange(limit)) for _ in range(BLOCK)]


def mixed(rng: random.Random, f: Format) -> list[int]:
    """Subnormals among the smallest normals."""
    top = rng.randrange(1, 3)
    return [
        f.word(rng, rng.choice((0, rng.randrange(1, top + 1)))) for _ in range(BLOCK)
    ]


def nonfinite(rng: random.Random, f: Format) -> list[int]:
    block = close(rng, f)
    for i in rng.sample(range(BLOCK), rng.randrange(1, 4)):
        fraction = rng.choice((0, f.hidden >> 1, rng.randrange(f.hidden)))
        block[i] = f.word(rng, f.nan_exponent, fraction)
    return block


def ties(rng: random.Random, f: Format) -> list[int]:
    """Words halfway between two int8 values, and one word that sets the scale."""
    top = rng.randrange(8, f.nan_exponent)
    block = [f.word(rng, top)]
    while len(block) < BLOCK:
        difference = rng.randrange(8)
        shift = f.fraction_bits - 6 + difference
        # A significand with its hidden 1, whose bits below `shift` are exactly a half
        kept = rng.randrange(f.hidden >> shift, f.hidden << 1 >> shift)
        significand = kept << shift | 1 << (shift - 1)
        block.append(f.word(rng, top - difference, significand - f.hidden))
    rng.shuffle(block)
    return block


def beside_ties(rng: random.Random, f: Format) -> list[int]:
    """Ties moved by at most one unit in the last place."""
    return [word + rng.randrange(-1, 2) for word in ties(rng, f)]


def clamped(rng: random.Random, f: Format) -> list[int]:
    """Some words at the top of the scale's range, which round to 128 or just below."""
    top = rng.randrange(1, f.nan_exponent)
    block = near(rng, f, top)
    for i in rng.sample(range(BLOCK), 8):
        fraction = rng.randrange(f.hidden - (f.hidden >> 6), f.hidden)
        block[i] = f.word(rng, top, fraction)
    return block


KINDS = (
    anywhere,
    close,
    low,
    high,
    zeros,
    subnormals,
    mixed,
    nonfinite,
    ties,
    beside_ties,
    clamped,
)


def check_coverage(f: Format, values: torch.Tensor, scales: torch.Tensor) -> None:
    """Fail if the blocks no longer reach the edges of the rounding rule."""
    finite = scales != NAN_SCALE
    # The exact values in int8 units
    units = torch.ldexp(values.double(), 133 - scales.int())
    units = torch.where(finite, units, 0)
    magnitude = units.abs()
    tie = (magnitude.frac() == HALF) & (magnitude < CLAMPED)
    even = magnitude.floor() % 2 == 0
    hits = {
        "tie rounds down": tie & even,
        "tie rounds up": tie & ~even,
        "clamps to 127": units >= CLAMPED,
        "clamps to -127": units <= -CLAMPED,
    }
    # FP24 flushes its subnormals, and those of FP16 are normal numbers in FP32.
    if f.dtype is not None:
        subnormal = (values != 0) & (values.abs() < torch.finfo(f.dtype).tiny)
        hits["subnormal gives a byte"] = subnormal & (magnitude > HALF)
    if f.dtype in (torch.float32, torch.bfloat16):
        hits["subnormal byte with scale 0"] = (scales == 0) & (magnitude > HALF)
        hits["subnormal byte with scale 1"] = (
            (scales == 1) & subnormal & (magnitude > HALF)
        )
    if f.dtype == torch.float32:
        # Closer to a tie than FP24 can tell apart
        distance = (magnitude.frac() - HALF).abs()
        hits["beside a tie"] = (distance > 0) & (distance < 2**-16)
    for name, hit in hits.items():
        assert hit.any(), name
    edges = {0, *f.scales, NAN_SCALE}
    assert edges <= set(scales.flatten().tolist()), "scales"


@cocotb.test()
async def compare(dut):
    for name, f in FORMATS.items():
        rng = random.Random(817)
        words = torch.tensor(
            [kind(rng, f) for _ in range(BLOCKS_PER_KIND) for kind in KINDS]
        )
        values = f.values(words)
        data, scales = quantize(values)
        check_coverage(f, values, scales)
        dut.format.value = f.code
        for i, (block, scale, want) in enumerate(
            zip(words.tolist(), scales.flatten().tolist(), data.tolist(), strict=True)
        ):
            dut.scale.value = scale
            exponents, got = [], []
            for word in block:
                dut.word.value = word
                await Timer(1, unit="ns")
                exponent, byte = divmod(int(dut.out.value), 256)
                exponents.append(exponent)
                got.append(byte)
            context = (name, i, scale, [hex(word) for word in block])
            # The hardware takes the largest of these as the scale.
            assert max(exponents) == scale, (context, exponents)
            assert got == want, (context, got, want)
