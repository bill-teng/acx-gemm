import pytest
import torch

from reference import dequantize, float_to_fp24, fp24_to_float, gemm, quantize


def test_quantizer_rounding_and_scale_selection():
    values = torch.zeros(2, 33)
    values[0, :7] = torch.tensor([1, -1, 1.9999, -1.9999, 0.5 / 64, 1.5 / 64, 2.5 / 64])
    values[0, 32] = -0.25
    values[1, 32] = float("nan")
    data, scales = quantize(values)
    assert data.is_contiguous() and scales.is_contiguous()
    assert data.dtype == scales.dtype == torch.uint8
    assert data.shape == (2, 64)
    assert scales.tolist() == [[127, 125], [0, 255]]
    assert data[0, :7].tolist() == [64, 192, 127, 129, 0, 2, 2]
    negative_64 = 0xC0
    assert data[0, 32].item() == negative_64
    assert not data[:, 33:].any()
    assert not data[1].any()


def test_fp24_and_dequantize_special_values():
    words = torch.tensor(
        [
            0x000000,
            0x800001,
            0x3F8000,
            0x420000,
            0xC28000,
            0x7F8000,
            0xFF8000,
            0x7FC000,
        ],
        dtype=torch.int32,
    )
    vals = fp24_to_float(words)
    assert vals[:5].tolist() == [0.0, 0.0, 1.0, 32.0, -64.0]
    assert torch.isposinf(vals[5]) and torch.isneginf(vals[6]) and torch.isnan(vals[7])

    roundtrip = float_to_fp24(vals)
    assert roundtrip[:7].tolist() == [
        0,
        0,
        0x3F8000,
        0x420000,
        0xC28000,
        0x7F8000,
        0xFF8000,
    ]
    fp24_nan = 0x7FC000
    assert roundtrip[7].item() == fp24_nan

    raw = torch.full(
        (1, 32), 128, dtype=torch.uint8
    )  # signed -128 -> -2.0 at scale 127
    assert torch.equal(
        dequantize(raw, torch.tensor([[127]], dtype=torch.uint8)),
        torch.full((1, 32), -2.0),
    )
    assert torch.isnan(dequantize(raw, torch.tensor([[255]], dtype=torch.uint8))).all()


@pytest.mark.parametrize(
    "value, word",
    [
        # Ties to even, and values just above and below a tie
        (1 + 2.0**-16, 0x3F8000),
        (1 + 3 * 2.0**-16, 0x3F8002),
        (1 + 2.0**-16 + 2.0**-23, 0x3F8001),
        (1 + 2.0**-16 - 2.0**-23, 0x3F8000),
        # Sign, and a carry into the exponent
        (-(1 + 3 * 2.0**-16), 0xBF8002),
        (2 - 2.0**-23, 0x400000),
        # Overflow boundary
        ((2 - 2.0**-15) * 2.0**127, 0x7F7FFF),
        ((2 - 2.0**-16) * 2.0**127, 0x7F8000),
        # Flush only results that are still subnormal after rounding
        (2.0**-126, 0x008000),
        (2.0**-126 * (1 - 2.0**-17), 0x008000),
        (-(2.0**-127), 0x000000),
    ],
)
def test_float_to_fp24_rounding(value, word):
    got = float_to_fp24(torch.tensor([value], dtype=torch.float32))
    assert got.item() & 0xFFFFFF == word


@pytest.mark.parametrize(
    "a, sa, b, sb, word",
    [
        # Raw -128 at the largest scale: -8192 * 2^-2 = -2048
        ([[-128]], [254], [[64]], [10], 0xC50000),
        # 65537 rounds to 65536 before 1 is added, and that sum ties to even
        (
            [[-128] * 4 + [1], [1]],
            [133] * 2,
            [[-128] * 4 + [1], [1]],
            [133] * 2,
            0x478000,
        ),
        # Blocks that overflow in opposite directions make an invalid sum
        (
            [[127] * 32, [127] * 32],
            [254] * 2,
            [[127] * 32, [-127] * 32],
            [254] * 2,
            0x7FC000,
        ),
        ([[127] * 32], [254], [[-127] * 32], [254], 0xFF8000),
        ([[0]], [255], [[0]], [0], 0x7FC000),
        ([[1]], [0], [[-1]], [0], 0x000000),
    ],
)
def test_gemm_rounds_each_block(a, sa, b, sb, word):
    def pack(blocks):
        padded = [block + [0] * (32 - len(block)) for block in blocks]
        return torch.tensor(padded, dtype=torch.int8).view(torch.uint8).reshape(1, -1)

    scales_a, scales_b = (torch.tensor([s], dtype=torch.uint8) for s in (sa, sb))
    assert gemm(pack(a), scales_a, pack(b), scales_b).item() == word


@pytest.mark.parametrize(
    "m, n, k",
    [
        # Block boundaries and tails
        (1, 32, 32),
        (5, 7, 97),
        (8, 32, 256),
        (16, 64, 512),
        # Decode and shared vision shapes
        (1, 24, 16384),
        (1, 32, 128),
        (1, 32, 4096),
        (1, 64, 4096),
        (1, 128, 128),
        (1, 128, 256),
        (1, 128, 4096),
        (1, 256, 128),
        (1, 288, 4096),
        (1, 512, 4096),
        (1, 1536, 4096),
        (1, 2048, 4096),
        (1, 4096, 1536),
        (1, 4096, 2048),
        (1, 4096, 8192),
        (1, 4096, 12288),
        (1, 4096, 16384),
        (1, 8192, 128),
        (1, 8192, 4096),
        (1, 12288, 4096),
        (1, 16384, 1536),
        (1, 32768, 512),
        (1, 154880, 4096),
        (128, 128, 1),
        (256, 4096, 4096),
        (256, 4096, 10240),
        (256, 10240, 4096),
        (1024, 64, 1024),
        (1024, 1024, 64),
        (1024, 1024, 1024),
        (1024, 1024, 1176),
        (1024, 1024, 4096),
        (1024, 3072, 1024),
        (1024, 4096, 1024),
        # Additional linear state reads in the simulation suite
        (2, 128, 128),
        (4, 128, 128),
        # Eight-row prefill
        (8, 24, 16384),
        (8, 32, 128),
        (8, 32, 4096),
        (8, 64, 4096),
        (8, 128, 128),
        (8, 128, 256),
        (8, 128, 4096),
        (8, 256, 128),
        (8, 288, 4096),
        (8, 512, 4096),
        (8, 1536, 4096),
        (8, 2048, 4096),
        (8, 4096, 1536),
        (8, 4096, 2048),
        (8, 4096, 8192),
        (8, 4096, 12288),
        (8, 4096, 16384),
        (8, 8192, 128),
        (8, 8192, 4096),
        (8, 12288, 4096),
        (8, 16384, 1536),
        (8, 32768, 512),
        (8, 154880, 4096),
        # 128-row prefill with 129 context tokens and seven expert rows
        (7, 2048, 4096),
        (7, 4096, 2048),
        (128, 24, 16384),
        (128, 32, 4096),
        (128, 33, 128),
        (128, 64, 4096),
        (128, 128, 128),
        (128, 128, 4096),
        (128, 129, 256),
        (128, 256, 129),
        (128, 288, 4096),
        (128, 512, 4096),
        (128, 1536, 4096),
        (128, 2048, 4096),
        (128, 4096, 1536),
        (128, 4096, 2048),
        (128, 4096, 8192),
        (128, 4096, 12288),
        (128, 4096, 16384),
        (128, 8192, 128),
        (128, 8192, 4096),
        (128, 12288, 4096),
        (128, 16384, 1536),
        (128, 32768, 512),
        (128, 154880, 4096),
    ],
)
def test_mxint8_gemm_matches_cpu_pytorch_matmul(m, n, k):
    rng = torch.Generator().manual_seed(815 + m + n + k)
    a = torch.randn(m, k, generator=rng, dtype=torch.float32)
    a_deq = dequantize(*quantize(a))
    deq_mm = torch.empty(m, n, dtype=torch.float32)
    ref_fp32 = torch.empty_like(deq_mm)

    # Bound the temporary weight buffers while computing every output at full K.
    columns = max(1, (1 << 22) // k)
    for start in range(0, n, columns):
        stop = min(start + columns, n)
        bt = torch.randn(stop - start, k, generator=rng, dtype=torch.float32)
        bt_deq = dequantize(*quantize(bt))
        deq_mm[:, start:stop] = a_deq @ bt_deq.T
        ref_fp32[:, start:stop] = a @ bt.T

    got = fp24_to_float(float_to_fp24(deq_mm))

    # Tight FP24 rounding tolerance against dequantized CPU PyTorch matmul.
    torch.testing.assert_close(got, deq_mm, rtol=1e-4, atol=1e-4)

    # Quantization + FP24 tolerance against full-precision CPU PyTorch matmul.
    rel_l2 = (got - ref_fp32).norm() / ref_fp32.norm()
    relative_error_limit = 2e-2
    assert rel_l2 < relative_error_limit
    # Allow at most ten quantization outliers per million outputs. Even
    # outliers must stay within twice the usual absolute error budget.
    atol = 0.05 * k**0.5
    close = torch.isclose(got, ref_fp32, rtol=0.05, atol=atol)
    assert (~close).sum().item() <= got.numel() // 100_000
    torch.testing.assert_close(got, ref_fp32, rtol=0.05, atol=2 * atol)
