import random
from dataclasses import replace

import pytest
import torch

from model.dispatch import Command, Host, ReferenceDevice
from reference import gemm, quantize


def _quantize_padded(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    data, scales = quantize(matrix)
    scales = torch.nn.functional.pad(scales, (0, -scales.size(-1) % 32)).contiguous()
    return data, scales


def _decode_fp24_words(buf: bytes, m: int, n: int) -> torch.Tensor:
    raw = (
        torch.frombuffer(bytearray(buf), dtype=torch.uint8)
        .reshape(m, n, 3)
        .to(torch.int32)
    )
    return raw[..., 0] | (raw[..., 1] << 8) | (raw[..., 2] << 16)


@pytest.mark.parametrize("m,n", [(1, 154880), (1, 35), (129, 4096), (65, 11), (1, 1)])
def test_distribution(m, n):
    cmd = Command(m, n, 65, m == 1, 0, 2**32, 2**40, 2**44, 2**48)
    for ports in (1, 2, 4, 8, 16):
        parts = list(cmd.split(ports))
        assert 1 <= len(parts) <= ports
        address = cmd.c_base
        for job in parts:
            assert job.c_base == address and address % 32 == 0
            pos = (address - cmd.c_base) // 3
            row, col = divmod(pos, n)
            assert job.a_base == cmd.a_base + 96 * row
            assert job.sa_base == cmd.sa_base + 32 * row
            assert job.b_base == cmd.b_base + 96 * col
            assert job.sb_base == cmd.sb_base + 32 * col
            address += job.m * job.n * 3
        assert address == cmd.c_base + m * n * 3


def test_ddr4_range_and_weight_address_domain():
    command = Command(1, 1024, 128, True, 0, 1 << 41, 4096, 8192, 1 << 20)
    for cores in (1, 8, 16, 32):
        shards = command.tc(cores)
        assert len(shards) == cores and sum(x.n for x in shards) == command.n
    shards = command.tc32()
    cores, columns_per_core = 32, 32
    assert len(shards) == cores and all(x.n == columns_per_core for x in shards)
    assert shards[-1].b_base == command.b_base + (cores - 1) * columns_per_core * 128
    for bad in [replace(command, sa_base=0), replace(command, sb_base=(1 << 34) - 32)]:
        with pytest.raises(ValueError):
            bad.tc32()
    with pytest.raises(ValueError):
        command.tc(4)


@pytest.mark.parametrize(
    "m,n,k,decode,tc,cores",
    [
        (1, 67, 65, True, True, 32),
        (5, 11, 97, False, True, 8),
        (4, 8, 4, False, False, 4),
        (3, 7, 1057, False, True, 8),
    ],
)
def test_host_passes_raw_row_and_col_activations_without_formatting(
    m, n, k, decode, tc, cores
):
    rng = torch.Generator().manual_seed(815 + m + n + k)
    a = torch.randn(m, k, generator=rng)
    b = torch.randn(k, n, generator=rng)
    a_q, sa_q = _quantize_padded(a)
    b_q, sb_q = _quantize_padded(b.T.contiguous())

    a_row_bytes = a_q.numpy().tobytes()
    sa_row_bytes = sa_q.numpy().tobytes()
    a_col_bytes = a_q.T.contiguous().numpy().tobytes()
    sa_col_bytes = sa_q.T.contiguous().numpy().tobytes()
    b_bytes = b_q.numpy().tobytes()
    sb_bytes = sb_q.numpy().tobytes()
    blocks = (k + 31) // 32
    want = gemm(a_q, sa_q[:, :blocks], b_q, sb_q[:, :blocks])

    base_cmd = Command(
        m=m,
        n=n,
        k=k,
        decode=decode,
        a_base=0x0010_0000,
        b_base=1 << 41,
        sa_base=0x0020_0000,
        sb_base=0x0030_0000,
        c_base=0x0040_0000,
    )

    device = ReferenceDevice()
    host = Host(device, cores=cores, tc=tc)
    host.load_weights(base_cmd, b_bytes, sb_bytes)

    got_row = host.run(base_cmd, a_row_bytes, sa_row_bytes)
    assert device.read(base_cmd.a_base, base_cmd.a_bytes) == a_row_bytes
    assert device.read(base_cmd.sa_base, base_cmd.sa_bytes) == sa_row_bytes
    assert torch.equal(_decode_fp24_words(got_row, m, n), want)

    col_cmd = replace(base_cmd, a_col_major=True)
    got_col = host.run(col_cmd, a_col_bytes, sa_col_bytes)
    assert device.read(col_cmd.a_base, col_cmd.a_bytes) == a_col_bytes
    assert device.read(col_cmd.sa_base, col_cmd.sa_bytes) == sa_col_bytes
    assert got_col == got_row


@pytest.mark.parametrize("m,n,k", [(40, 32, 129), (33, 32, 2048), (1, 1057, 640)])
def test_sharding_does_not_change_the_result(m, n, k):
    cmd = Command(m, n, k, m == 1, 0, 1 << 41, 1 << 28, 1 << 29, 1 << 30)
    rng = random.Random(m * n + k)
    a, b = rng.randbytes(cmd.a_bytes), rng.randbytes(cmd.b_bytes)
    sa, sb = (
        bytes(rng.choices(range(120, 134), k=size))
        for size in (cmd.sa_bytes, cmd.sb_bytes)
    )
    results = [
        Host(ReferenceDevice(), cores=cores).run(cmd, a, sa, weights=b, b_scales=sb)
        for cores in (1, 8, 32)
    ]
    assert results[0] == results[1] == results[2]


def test_host_dispatches_descriptors_and_validates_lengths():
    seen = []

    class SpyDevice(ReferenceDevice):
        def execute(self, descriptors):
            seen.append(list(descriptors))
            super().execute(descriptors)

    rng = torch.Generator().manual_seed(42)
    a = torch.randn(1, 64, generator=rng)
    b = torch.randn(64, 96, generator=rng)
    a_q, sa_q = _quantize_padded(a)
    b_q, sb_q = _quantize_padded(b.T.contiguous())
    cmd = Command(1, 96, 64, True, 0, 1 << 41, 0x1000, 0x2000, 0x4000)

    host = Host(SpyDevice(), cores=8, tc=True)
    out = host.run(
        cmd,
        a_q.numpy().tobytes(),
        sa_q.numpy().tobytes(),
        weights=b_q.numpy().tobytes(),
        b_scales=sb_q.numpy().tobytes(),
    )
    assert seen == [cmd.tc(8)]
    want = gemm(a_q, sa_q[:, :2], b_q, sb_q[:, :2])
    assert torch.equal(_decode_fp24_words(out, 1, 96), want)

    with pytest.raises(ValueError):
        host.load_activations(cmd, b"\x00", sa_q.numpy().tobytes())
    with pytest.raises(ValueError):
        host.load_activations(cmd, a_q.numpy().tobytes(), b"\x00")
    with pytest.raises(ValueError):
        host.run(
            cmd,
            a_q.numpy().tobytes(),
            sa_q.numpy().tobytes(),
            weights=b_q.numpy().tobytes(),
        )
    with pytest.raises(KeyError):
        ReferenceDevice().read(0x1000, 32)
