import math
import threading
from types import SimpleNamespace

import acx
import pytest
import torch

from reference import gemm, quantize

DDR4, GDDR6 = acx.memory.ddr4, acx.memory.gddr6
SLOT = "0000:03:00.0"


class ReferenceDriver:
    """A card whose engines compute with the PyTorch reference."""

    def __init__(self, slot):
        self.slot = slot
        self.stores = {DDR4: bytearray(2**22), GDDR6: bytearray(2**22)}

    def write(self, memory, offset, data):
        self.stores[memory][offset : offset + len(data)] = data

    def read(self, memory, offset, size):
        return bytes(self.stores[memory][offset : offset + size])

    def rows(self, memory, offset, count, stride):
        data = torch.tensor(list(self.read(memory, offset, count * stride)))
        return data.to(torch.uint8).reshape(count, stride)

    def execute(self, commands):
        for job in commands:
            blocks = math.ceil(job.k / 32)
            data, scales = 32 * blocks, 32 * math.ceil(blocks / 32)
            words = gemm(
                self.rows(DDR4, job.a_base, job.m, data),
                self.rows(DDR4, job.sa_base, job.m, scales)[:, :blocks],
                self.rows(GDDR6, job.b_base, job.n, data),
                self.rows(DDR4, job.sb_base, job.n, scales)[:, :blocks],
            )
            self.write(DDR4, job.c_base, pack(words))


def reference_device():
    return acx.device(SLOT, ReferenceDriver)


def fake_device(execute):
    """A device that reads one byte and hands jobs to a function."""
    driver = SimpleNamespace(read=lambda *_: b"0", execute=execute)
    return acx.device(SLOT, lambda _: driver)


def start_small_job(device):
    """Start a job with M = N = 1 and K = 32."""
    sizes = [(32, DDR4), (32, DDR4), (32, GDDR6), (32, DDR4), (3, DDR4)]
    buffers = [acx.bo(device, size, memory) for size, memory in sizes]
    return acx.gemm(device)(*buffers, 1, 1, 32)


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
    device = reference_device()
    c = acx.bo(device, 3 * m * n, DDR4)
    acx.gemm(device, engines)(*load_operands(device, *operands), c, m, n, k).wait()
    assert c.read() == want


def test_quantized_weights_stay_loaded_between_runs():
    m, n, k = 2, 40, 100
    rng = torch.Generator().manual_seed(815)
    device = reference_device()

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
    device = reference_device()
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
    device = reference_device()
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
    device = reference_device()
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
            (a, sa, b, sb, acx.bo(reference_device(), 12, DDR4), m, n, k),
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
    device = reference_device()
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


def test_wait_raises_the_driver_error_each_time():
    def execute(_):
        raise OSError("engine 3")

    run = start_small_job(fake_device(execute))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="OSError: engine 3"):
            run.wait()


def test_dropping_a_run_waits_without_blocking_python():
    started, done = threading.Event(), threading.Event()

    def execute(_):
        started.set()
        done.wait(0.05)
        done.set()

    run = start_small_job(fake_device(execute))
    assert started.wait(10)
    del run
    assert done.is_set()


def test_read_rejects_a_wrong_size():
    buffer = acx.bo(fake_device(lambda _: None), 2, DDR4)
    with pytest.raises(RuntimeError, match="wrong size"):
        buffer.read()


def test_device_connects_to_its_slot():
    opened = []

    def connect(slot):
        opened.append(ReferenceDriver(slot))
        return opened[0]

    acx.bo(acx.device(SLOT, connect), 2, GDDR6).write(b"ab")
    assert opened[0].slot == SLOT
    assert opened[0].read(GDDR6, 0, 2) == b"ab"

    def fail(slot):
        raise OSError(f"no card in {slot}")

    with pytest.raises(OSError, match=SLOT):
        acx.device(SLOT, fail)


def test_enumerate_devices_lists_slots():
    assert isinstance(acx.enumerate_devices(), list)
