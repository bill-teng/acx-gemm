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
    exp = (bits >> 23) & 0xFF
    sign = (bits >> 8) & 0x800000
    # Round-to-nearest-even from 23-bit mantissa to 15-bit mantissa.
    rounded = ((bits & 0x7FFFFFFF) + 0x7F + ((bits >> 8) & 1)) >> 8
    out = sign | (rounded & 0x7FFFFF)
    out = torch.where(exp == 0, 0, out)
    out = torch.where(torch.isinf(x), sign | INF, out)
    out = torch.where(torch.isnan(x), NAN, out)
    return out
