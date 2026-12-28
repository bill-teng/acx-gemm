"""CPU PyTorch codecs for packed MXINT8 inputs and FP24 outputs."""

from __future__ import annotations

import torch

NAN = 0x7FC000
INF = 0x7F8000
NAN_SCALE = 0xFF


def quantize(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [..., K] into contiguous uint8 elements and E8M0 scale bytes.

    K is padded to 32. Supply B transposed so blocks run down its columns.
    All-zero blocks use scale byte 0. Nonfinite blocks use byte 255.
    """
    if not tensor.ndim or not tensor.size(-1) or not tensor.is_floating_point():
        raise ValueError("expected a real floating tensor with nonempty trailing K")
    padded = torch.nn.functional.pad(
        tensor.detach().double(), (0, -tensor.size(-1) % 32)
    )
    blocks = padded.unflatten(-1, (-1, 32))
    peak = blocks.abs().amax(dim=-1)
    finite = torch.isfinite(peak)
    exponent = torch.frexp(peak).exponent.sub(1).clamp(-127, 127)
    exponent = torch.where(peak == 0, -127, exponent)
    scale = torch.where(finite, exponent + 127, NAN_SCALE).to(torch.uint8)
    raw = torch.ldexp(blocks, (6 - exponent).unsqueeze(-1))
    raw = torch.where(finite.unsqueeze(-1), raw, 0).round().clamp(-127, 127)
    return raw.to(torch.int8).view(torch.uint8).reshape(
        padded.shape
    ).contiguous(), scale.contiguous()


def dequantize(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize packed MXINT8 (uint8 elements, E8M0 scales) to CPU float32."""
    if data.dtype != torch.uint8 or scales.dtype != torch.uint8 or data.size(-1) % 32:
        raise ValueError("expected packed MXINT8 uint8 tensors with K divisible by 32")
    blocks = data.view(torch.int8).to(torch.float32).unflatten(-1, (-1, 32))
    exponents = (scales.to(torch.int32) - 133).unsqueeze(-1)
    values = torch.ldexp(blocks, exponents)
    values = torch.where(scales.unsqueeze(-1) == NAN_SCALE, float("nan"), values)
    return values.flatten(-2)


def fp24_to_float(words: torch.Tensor) -> torch.Tensor:
    """Convert raw FP24 words (int32) to CPU float32, flushing subnormals to +0."""
    raw = words.to(dtype=torch.int32) & 0xFFFFFF
    raw = torch.where((raw & 0x7F8000) == 0, 0, raw)
    return (raw << 8).view(torch.float32)


def float_to_fp24(values: torch.Tensor) -> torch.Tensor:
    """Round CPU float32 values to raw FP24 words (int32, RNE, FTZ subnormals)."""
    x = values.to(dtype=torch.float32).contiguous()
    bits = x.view(torch.int32)
    sign = (bits >> 8) & 0x800000
    # Round-to-nearest-even from 23-bit mantissa to 15-bit mantissa.
    rounded = ((bits & 0x7FFFFFFF) + 0x7F + ((bits >> 8) & 1)) >> 8
    out = sign | (rounded & 0x7FFFFF)
    out = torch.where((out & 0x7F8000) == 0, 0, out)
    out = torch.where(torch.isinf(x), sign | INF, out)
    out = torch.where(torch.isnan(x), NAN, out)
    return out


def _round_fp24(x: torch.Tensor) -> torch.Tensor:
    """Round float64 values to FP24 precision and range, flushing subnormals to +0."""
    fraction, exponent = torch.frexp(x)
    y = torch.ldexp((fraction * 2**16).round(), exponent - 16)
    y = torch.where(y.abs() < 2.0**-126, 0.0, y)
    y = torch.where(
        y.abs() >= 2.0**128, torch.copysign(torch.full_like(y, torch.inf), y), y
    )
    return torch.where(torch.isfinite(x), y, x)


def gemm(
    a: torch.Tensor, sa: torch.Tensor, b: torch.Tensor, sb: torch.Tensor
) -> torch.Tensor:
    """Multiply packed MXINT8 A and transposed B into raw FP24 words [M, N].

    This follows the hardware bit for bit. Each 32-element block is reduced
    exactly and rounded to FP24, then added to the accumulator in ascending K
    order and rounded again. float64 holds each block exactly, and has enough
    precision that rounding a sum of two FP24 values twice changes nothing.
    """
    a_blocks = a.view(torch.int8).double().unflatten(-1, (-1, 32))
    b_blocks = b.view(torch.int8).double().unflatten(-1, (-1, 32))
    acc = torch.zeros(a.size(0), b.size(0), dtype=torch.float64)
    for t in range(a_blocks.size(1)):
        scale_a, scale_b = sa[:, t, None].int(), sb[None, :, t].int()
        dot = a_blocks[:, t] @ b_blocks[:, t].T
        block = _round_fp24(torch.ldexp(dot, scale_a + scale_b - 266))
        is_nan = (scale_a == NAN_SCALE) | (scale_b == NAN_SCALE)
        acc = _round_fp24(acc + torch.where(is_nan, torch.nan, block))
    return float_to_fp24(acc.float()) & 0xFFFFFF
