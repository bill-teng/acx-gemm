import math
import struct

import acx
import pytest
import torch

from reference import gemm

DESCRIPTOR_BYTES = 64


def pack(words):
    return words.numpy().astype("<u4").view("u1").reshape(-1, 4)[:, :3].tobytes()


def execute(memory, queue, count):
    """Run queued descriptors as an engine does, computing with the PyTorch reference."""

    def rows(offset, count, stride):
        data = torch.frombuffer(memory, dtype=torch.uint8)
        return data[offset : offset + count * stride].reshape(count, stride)

    for i in range(count):
        fields = struct.unpack_from("<6I5Q", memory, queue + i * DESCRIPTOR_BYTES)
        kernel, _, m, n, k, reserved, a, b, sa, sb, c = fields
        assert (kernel, reserved) == (1, 0)
        blocks = math.ceil(k / 32)
        data, scales = 32 * blocks, 32 * math.ceil(blocks / 32)
        words = gemm(
            rows(a, m, data),
            rows(sa, m, scales)[:, :blocks],
            rows(b, n, data),
            rows(sb, n, scales)[:, :blocks],
        )
        memory[c : c + 3 * m * n] = pack(words)


def test_descriptor_bytes():
    descriptor = acx.gemm_descriptor(
        m=2, n=3, k=2**32 - 1, decode=True, a_base=32, b_base=2**63, c_base=2**40
    )
    assert bytes(descriptor).hex(" ", 8) == (
        "0100000001000000 0200000003000000 ffffffff00000000 2000000000000000 "
        "0000000000000080 0000000000000000 0000000000000000 0000000000010000"
    )
    scales = acx.gemm_descriptor(1, 1, 1, False, sa_base=64, sb_base=96)
    assert struct.unpack("<6I5Q", bytes(scales)) == (1, 0, 1, 1, 1, 0, 0, 0, 64, 96, 0)


@pytest.mark.parametrize("engines", [1, 8, 32])
@pytest.mark.parametrize(
    "m, n, k, scales",
    [
        (1, 67, 65, (120, 134)),
        (1, 1057, 640, (120, 134)),
        (5, 11, 97, (120, 134)),
        (3, 7, 1057, (120, 134)),
        (33, 32, 2048, (120, 134)),
        (40, 32, 129, (120, 134)),
        # Every scale byte, including NaN, overflow and underflow
        (16, 33, 64, (0, 256)),
        (1, 512, 32, (0, 256)),
    ],
)
def test_split_queue_matches_whole_job(engines, m, n, k, scales):
    """Random bytes fill the padding too, so a wrong stride or count changes C."""
    rng = torch.Generator().manual_seed(815 + m + n + k)
    blocks = math.ceil(k / 32)
    scale_stride = 32 * math.ceil(blocks / 32)

    def draw(low, high, rows, stride):
        return torch.randint(
            low, high, (rows, stride), generator=rng, dtype=torch.uint8
        )

    a, b = draw(0, 256, m, 32 * blocks), draw(0, 256, n, 32 * blocks)
    sa, sb = draw(*scales, m, scale_stride), draw(*scales, n, scale_stride)
    memory, bases = bytearray(), []
    for operand in (a, b, sa, sb):
        bases.append(len(memory))
        memory += operand.numpy().tobytes()
    c_base = len(memory)
    memory += bytes(math.ceil(3 * m * n / DESCRIPTOR_BYTES) * DESCRIPTOR_BYTES)
    queue = math.ceil(len(memory) / DESCRIPTOR_BYTES) * DESCRIPTOR_BYTES
    memory += bytes(queue - len(memory))
    parts = acx.gemm_descriptor(m, n, k, m == 1, *bases, c_base).split(engines)
    memory += b"".join(map(bytes, parts))
    execute(memory, queue, len(parts))
    want = pack(gemm(a, sa[:, :blocks], b, sb[:, :blocks]))
    assert memory[c_base : c_base + 3 * m * n] == want


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("m, n", [(1, 154880), (1, 35), (129, 4096), (65, 11), (1, 1)])
@pytest.mark.parametrize("engines", [1, 2, 4, 8, 16, 32])
def test_split_covers_c_in_aligned_slices(decode, m, n, engines):
    k, data_stride, scale_stride = 65, 96, 32
    job = acx.gemm_descriptor(m, n, k, decode, 0, 2**32, 2**40, 2**44, 2**48)
    parts = job.split(engines)
    assert 1 <= len(parts) <= engines
    c_base = job.c_base
    for part in parts:
        assert part.c_base == c_base and c_base % 32 == 0
        row, column = divmod((c_base - job.c_base) // 3, n)
        assert part.a_base == job.a_base + data_stride * row
        assert part.sa_base == job.sa_base + scale_stride * row
        assert part.b_base == job.b_base + data_stride * column
        assert part.sb_base == job.sb_base + scale_stride * column
        assert part.k == k and part.decode == decode
        c_base += 3 * part.m * part.n
    assert c_base == job.c_base + 3 * m * n


def test_split_uses_every_engine():
    parts = acx.gemm_descriptor(1, 1024, 128, True).split(32)
    assert [part.n for part in parts] == [32] * 32


@pytest.mark.parametrize("m, n, k, engines", [(1, 32, 32, 0), (2, 0, 32, 4)])
def test_split_rejects_empty_jobs(m, n, k, engines):
    with pytest.raises(ValueError, match="must be positive"):
        acx.gemm_descriptor(m, n, k, False).split(engines)
