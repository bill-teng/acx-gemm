import pytest
import torch

from reference import dequantize, float_to_fp24, fp24_to_float, quantize
from tests.shapes import shapes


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
    assert data[0, 32].item() == 192
    assert not data[:, 33:].any()
    assert not data[1].any()


def test_fp24_and_dequantize_special_values():
    words = torch.tensor(
        [0x000000, 0x800001, 0x3F8000, 0x420000, 0xC28000, 0x7F8000, 0xFF8000, 0x7FC000],
        dtype=torch.int32,
    )
    vals = fp24_to_float(words)
    assert vals[:5].tolist() == [0.0, 0.0, 1.0, 32.0, -64.0]
    assert torch.isposinf(vals[5]) and torch.isneginf(vals[6]) and torch.isnan(vals[7])

    roundtrip = float_to_fp24(vals)
    assert roundtrip[:7].tolist() == [0, 0, 0x3F8000, 0x420000, 0xC28000, 0x7F8000, 0xFF8000]
    assert roundtrip[7].item() == 0x7FC000

    raw = torch.full((1, 32), 128, dtype=torch.uint8)  # signed -128 -> -2.0 at scale 127
    assert torch.equal(
        dequantize(raw, torch.tensor([[127]], dtype=torch.uint8)),
        torch.full((1, 32), -2.0),
    )
    assert torch.isnan(dequantize(raw, torch.tensor([[255]], dtype=torch.uint8))).all()


def test_model_modes_and_tails():
    decode = shapes()
    assert decode["lm_head"] == (1, 154880, 4096)
    assert decode["mlp.gate"] == (1, 288, 4096)
    assert decode["visual.patch_embed.proj"] == (1024, 1024, 1176)
    assert decode["visual.merger.gate_proj"] == (256, 10240, 4096)
    prefill = shapes(128, context=129, expert_rows=7)
    assert prefill["mlp.gate_proj"] == (128, 12288, 4096)
    assert prefill["mlp.experts.gate_proj"] == (7, 2048, 4096)
    assert prefill["mla.values"] == (128, 256, 129)
    assert prefill["linear.o_proj"] != prefill["mla.o_proj"]
    with pytest.raises(ValueError):
        shapes(expert_rows=2)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 32, 32),
        (5, 7, 97),
        (8, 32, 256),
        (16, 64, 512),
        shapes(1)["indexer.weights_proj"],
        shapes(8)["indexer.weights_proj"],
    ],
)
def test_mxint8_gemm_matches_cpu_pytorch_matmul(shape):
    m, n, k = shape
    rng = torch.Generator().manual_seed(815 + m + n + k)
    a = torch.randn(m, k, generator=rng, dtype=torch.float32)
    b = torch.randn(k, n, generator=rng, dtype=torch.float32)

    a_q, sa = quantize(a)
    b_q, sb = quantize(b.T.contiguous())
    deq_mm = dequantize(a_q, sa) @ dequantize(b_q, sb).T
    got = fp24_to_float(float_to_fp24(deq_mm))

    # Tight FP24 rounding tolerance against dequantized CPU PyTorch matmul.
    torch.testing.assert_close(got, deq_mm, rtol=1e-4, atol=1e-4)

    # Quantization + FP24 tolerance against full-precision CPU PyTorch matmul.
    ref_fp32 = a @ b
    rel_l2 = (got - ref_fp32).norm() / ref_fp32.norm()
    assert rel_l2 < 2e-2
    torch.testing.assert_close(got, ref_fp32, rtol=5e-2, atol=5e-2 * (k**0.5))
