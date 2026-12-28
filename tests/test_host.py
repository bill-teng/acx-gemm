import math

import acx
import pytest
import torch

from reference import gemm, quantize

DDR4, GDDR6 = acx.memory.ddr4, acx.memory.gddr6


def software_device():
    return acx.device(acx.software_board())


def load(device, data, memory):
    buffer = acx.bo(device, data.numel(), memory)
    buffer.write(data)
    return buffer


def load_operands(device, a, sa, b, sb):
    """Load A, its scales, B and its scales, in the order that acx.gemm takes them."""
    memories = (DDR4, DDR4, GDDR6, DDR4)
    return [load(device, x, memory) for x, memory in zip((a, sa, b, sb), memories)]


def random_operands(m, n, k, scales):
    """Raw bytes with nonzero padding, so a wrong stride or count changes the result."""
    rng = torch.Generator().manual_seed(815 + m + n + k)
    blocks = math.ceil(k / 32)
    scale_stride = 32 * math.ceil(blocks / 32)

    def draw(low, high, rows, stride):
        return torch.randint(
            low, high, (rows, stride), generator=rng, dtype=torch.uint8
        )

    a, b = draw(0, 256, m, 32 * blocks), draw(0, 256, n, 32 * blocks)
    sa, sb = draw(*scales, m, scale_stride), draw(*scales, n, scale_stride)
    words = gemm(a, sa[:, :blocks], b, sb[:, :blocks])
    return (a, sa, b, sb), pack(words)


def pack(words):
    return words.numpy().astype("<u4").view("u1").reshape(-1, 4)[:, :3].tobytes()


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
def test_gemm_matches_reference(engines, m, n, k, scales):
    operands, want = random_operands(m, n, k, scales)
    device = software_device()
    c = acx.bo(device, 3 * m * n, DDR4)
    acx.gemm(device, engines)(*load_operands(device, *operands), c, m, n, k).wait()
    assert c.read() == want


def test_quantized_weights_stay_loaded_between_runs():
    m, n, k = 2, 40, 100
    rng = torch.Generator().manual_seed(815)
    device = software_device()

    def quantized(rows):
        data, scales = quantize(torch.randn(rows, k, generator=rng))
        return data, torch.nn.functional.pad(scales, (0, -scales.size(-1) % 32))

    b, sb = quantized(n)
    b_bo, sb_bo = load(device, b, GDDR6), load(device, sb, DDR4)
    multiply = acx.gemm(device)
    for _ in range(2):
        a, sa = quantized(m)
        a_bo, sa_bo = load(device, a, DDR4), load(device, sa, DDR4)
        c = acx.bo(device, 3 * m * n, DDR4)
        multiply(a_bo, sa_bo, b_bo, sb_bo, c, m, n, k).wait()
        blocks = math.ceil(k / 32)
        assert c.read() == pack(gemm(a, sa[:, :blocks], b, sb[:, :blocks]))


def test_run_outlives_the_other_handles():
    operands, want = random_operands(1, 512, 640, (120, 134))
    device = software_device()
    c = acx.bo(device, len(want), DDR4)
    run = acx.gemm(device)(*load_operands(device, *operands), c, 1, 512, 640)
    del device
    run.wait()
    run.wait()
    assert c.read() == want


@pytest.mark.parametrize("m, n", [(1, 154880), (1, 35), (129, 4096), (65, 11), (1, 1)])
@pytest.mark.parametrize("engines", [1, 2, 4, 8, 16, 32])
def test_split_covers_c_in_aligned_slices(m, n, engines):
    k, data_stride, scale_stride = 65, 96, 32
    job = acx.gemm.command(m, n, k, 0, 2**32, 2**40, 2**44, 2**48)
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
        assert part.k == k and part.decode == (part.m == 1)
        c_base += 3 * part.m * part.n
    assert c_base == job.c_base + 3 * m * n


def test_split_uses_every_engine():
    parts = acx.gemm.command(1, 1024, 128).split(32)
    assert [part.n for part in parts] == [32] * 32


def test_memory_is_bounded_and_reused():
    device = software_device()
    whole = acx.bo(device, 16 * 2**30, DDR4)
    with pytest.raises(RuntimeError, match="out of DDR4"):
        acx.bo(device, 1, DDR4)
    acx.bo(device, 32 * 2**30, GDDR6)
    del whole
    first, middle, last = (acx.bo(device, 100, DDR4) for _ in range(3))
    first.write(torch.full((100,), 1, dtype=torch.uint8))
    last.write(torch.full((100,), 3, dtype=torch.uint8))
    del middle
    middle = acx.bo(device, 64, DDR4)
    middle.write(torch.full((64,), 2, dtype=torch.uint8))
    assert first.read() == b"\x01" * 100
    assert middle.read() == b"\x02" * 64
    assert last.read() == b"\x03" * 100


def test_gemm_rejects_mismatched_buffers():
    m, n, k = 2, 2, 32
    operands, _ = random_operands(m, n, k, (120, 134))
    device = software_device()
    multiply = acx.gemm(device)
    a, sa, b, sb = load_operands(device, *operands)
    c = acx.bo(device, 3 * m * n, DDR4)
    for args, message in [
        ((a, sa, b, sb, c, m, n, 0), "must be positive"),
        ((a, sa, b, sb, c, m, n, 33), "a needs 2 x 64 bytes, has 64"),
        ((a, sa, b, sb, a, m, n, k), "c needs 2 x 6 bytes, has 64"),
        ((b, sa, a, sb, c, m, n, k), "a is in the wrong memory"),
        ((a, sa, a, sb, c, m, n, k), "b is in the wrong memory"),
        (
            (a, sa, b, sb, acx.bo(software_device(), 12, DDR4), m, n, k),
            "another device",
        ),
    ]:
        with pytest.raises(ValueError, match=message):
            _ = multiply(*args)
    # With k = 3 * n, C is as large as A.
    m, n, k = 3, 32, 96
    operands, _ = random_operands(m, n, k, (120, 134))
    a, sa, b, sb = load_operands(device, *operands)
    with pytest.raises(ValueError, match="must not be an input"):
        _ = multiply(a, sa, b, sb, a, m, n, k)


def test_rejects_invalid_arguments():
    device = software_device()
    for engines in (0, 33):
        with pytest.raises(ValueError, match="engines"):
            acx.gemm(device, engines)
    for command, engines in [
        (acx.gemm.command(1, 32, 32), 0),
        (acx.gemm.command(2, 0, 32), 4),
    ]:
        with pytest.raises(ValueError, match="must be positive"):
            command.split(engines)
    with pytest.raises(ValueError, match="size"):
        acx.bo(device, 0, DDR4)
    buffer = acx.bo(device, 32, DDR4)
    with pytest.raises(ValueError, match="expected 32 bytes, got 31"):
        buffer.write(bytes(31))
    # Converting these to uint8 would silently change the raw bytes.
    for dtype in (torch.int8, torch.float32):
        with pytest.raises(TypeError):
            buffer.write(torch.zeros(32, dtype=dtype))


def test_enumerate_devices_lists_slots():
    assert isinstance(acx.enumerate_devices(), list)
