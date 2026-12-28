"""Host-side descriptor dispatch and raw device memory transfers for gemm_array."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

MAX_PORTS = 32


@dataclass(frozen=True)
class Command:
    m: int
    n: int
    k: int
    decode: bool
    a_base: int
    b_base: int
    sa_base: int
    sb_base: int
    c_base: int
    a_col_major: bool = False

    @property
    def blocks(self) -> int:
        return (self.k + 31) // 32

    @property
    def data_stride(self) -> int:
        return self.blocks * 32

    @property
    def scale_stride(self) -> int:
        return ((self.blocks + 31) // 32) * 32

    @property
    def a_bytes(self) -> int:
        return self.m * self.data_stride

    @property
    def b_bytes(self) -> int:
        return self.n * self.data_stride

    @property
    def sa_bytes(self) -> int:
        return self.m * self.scale_stride

    @property
    def sb_bytes(self) -> int:
        return self.n * self.scale_stride

    @property
    def c_bytes(self) -> int:
        return self.m * self.n * 3

    def tc(self, cores=32):
        """Validate local DDR4 ranges on VP815 before issuing descriptors.

        B is a NoC address, with the channel mapping supplied by the board shell.
        The independent DDR4 ranges are local byte offsets in the 16 GiB device.
        """
        if cores not in (1, 8, 16, 32):
            raise ValueError("cores must be 1, 8, 16, or 32")
        spans = sorted(
            [
                (self.a_base, self.a_bytes),
                (self.sa_base, self.sa_bytes),
                (self.sb_base, self.sb_bytes),
                (self.c_base, self.c_bytes),
            ]
        )
        end = 0
        for base, length in spans:
            if base < end or base + length > 16 * 1024**3:
                raise ValueError("DDR4 regions overlap or exceed board capacity")
            end = base + length
        return list(self.split(cores))

    def tc32(self):
        return self.tc(32)

    def split(self, ports):
        if not (
            1 <= ports <= MAX_PORTS
            and all(0 < d < 2**32 for d in (self.m, self.n, self.k))
        ):
            raise ValueError("invalid dimensions or port count")
        stride = self.data_stride
        scale = self.scale_stride
        for addr, length in (
            (self.a_base, self.a_bytes),
            (self.b_base, self.b_bytes),
            (self.sa_base, self.sa_bytes),
            (self.sb_base, self.sb_bytes),
            (self.c_base, self.c_bytes),
        ):
            if addr < 0 or addr % 32 or addr + length > 2**64:
                raise ValueError("unaligned or overflowing AXI address")
        # A single row can split on columns. Multiple rows require full C row strides
        # and contiguous row slices of A.
        columns = self.m == 1
        if not columns and self.a_col_major:
            yield self
            return
        length = self.n if columns else self.m
        unit = 32 if columns else 32 // math.gcd(self.n, 32)
        groups = (length + unit - 1) // unit
        active = min(ports, groups)
        for i in range(active):
            lo = (i * groups // active) * unit
            hi = min(length, ((i + 1) * groups // active) * unit)
            if columns:
                yield replace(
                    self,
                    n=hi - lo,
                    b_base=self.b_base + lo * stride,
                    sb_base=self.sb_base + lo * scale,
                    c_base=self.c_base + lo * 3,
                )
            else:
                yield replace(
                    self,
                    m=hi - lo,
                    a_base=self.a_base + lo * stride,
                    sa_base=self.sa_base + lo * scale,
                    c_base=self.c_base + lo * self.n * 3,
                )


class Device(Protocol):
    """Minimal host-to-accelerator interface for raw transfers and descriptor execution."""

    def write(self, addr: int, data: bytes | bytearray | memoryview) -> None: ...
    def read(self, addr: int, size: int) -> bytes: ...
    def execute(self, descriptors: Sequence[Command]) -> None: ...


class ReferenceDevice:
    """In-memory software device backed by the exact MXINT8 -> FP24 reference model."""

    def __init__(self) -> None:
        self._regions: list[tuple[int, bytearray]] = []

    def write(self, addr: int, data: bytes | bytearray | memoryview) -> None:
        if addr < 0:
            raise ValueError("negative address")
        payload = bytes(data)
        if not payload:
            return
        new_lo = addr
        new_hi = addr + len(payload)
        overlapping: list[tuple[int, bytearray]] = []
        remaining: list[tuple[int, bytearray]] = []
        for lo, buf in self._regions:
            hi = lo + len(buf)
            if lo <= new_hi and hi >= new_lo:
                overlapping.append((lo, buf))
            else:
                remaining.append((lo, buf))
        merged_lo = min([new_lo, *(lo for lo, _ in overlapping)])
        merged_hi = max([new_hi, *(lo + len(buf) for lo, buf in overlapping)])
        merged = bytearray(merged_hi - merged_lo)
        for lo, buf in overlapping:
            off = lo - merged_lo
            merged[off : off + len(buf)] = buf
        off = new_lo - merged_lo
        merged[off : off + len(payload)] = payload
        remaining.append((merged_lo, merged))
        remaining.sort(key=lambda item: item[0])
        self._regions = remaining

    def read(self, addr: int, size: int) -> bytes:
        if addr < 0 or size < 0:
            raise ValueError("negative address or size")
        if size == 0:
            return b""
        end = addr + size
        for lo, buf in self._regions:
            if lo <= addr and end <= lo + len(buf):
                return bytes(buf[addr - lo : end - lo])
        raise KeyError(f"unmapped memory range [{addr:#x}, {end:#x})")

    def execute(self, descriptors: Sequence[Command]) -> None:
        import torch

        from reference import gemm

        for shard in descriptors:
            if not all(0 < d < 2**32 for d in (shard.m, shard.n, shard.k)) or any(
                a < 0 or a % 32
                for a in (
                    shard.a_base,
                    shard.b_base,
                    shard.sa_base,
                    shard.sb_base,
                    shard.c_base,
                )
            ):
                raise ValueError("invalid descriptor")
            blocks = shard.blocks
            raw_a = torch.frombuffer(
                bytearray(self.read(shard.a_base, shard.a_bytes)), dtype=torch.uint8
            )
            raw_sa = torch.frombuffer(
                bytearray(self.read(shard.sa_base, shard.sa_bytes)), dtype=torch.uint8
            )
            if shard.a_col_major:
                a = raw_a.reshape(shard.data_stride, shard.m).T.contiguous()
                sa = raw_sa.reshape(shard.scale_stride, shard.m)[
                    :blocks, :
                ].T.contiguous()
            else:
                a = raw_a.reshape(shard.m, shard.data_stride)
                sa = raw_sa.reshape(shard.m, shard.scale_stride)[
                    :, :blocks
                ].contiguous()
            b = torch.frombuffer(
                bytearray(self.read(shard.b_base, shard.b_bytes)), dtype=torch.uint8
            ).reshape(shard.n, shard.data_stride)
            sb = (
                torch.frombuffer(
                    bytearray(self.read(shard.sb_base, shard.sb_bytes)),
                    dtype=torch.uint8,
                )
                .reshape(shard.n, shard.scale_stride)[:, :blocks]
                .contiguous()
            )
            out = gemm(a, sa, b, sb)
            packed = (
                torch.stack((out & 0xFF, (out >> 8) & 0xFF, (out >> 16) & 0xFF), dim=-1)
                .to(torch.uint8)
                .contiguous()
            )
            self.write(shard.c_base, packed.numpy().tobytes())


class Host:
    """Zero-formatting host driver: loads raw buffers, passes descriptors, reads raw results."""

    def __init__(self, device: Device, *, cores: int = 32, tc: bool = True) -> None:
        self.device = device
        self.cores = cores
        self.tc = tc

    def load_activations(
        self,
        cmd: Command,
        data: bytes | bytearray | memoryview,
        scales: bytes | bytearray | memoryview,
    ) -> None:
        if len(data) != cmd.a_bytes:
            raise ValueError(
                f"expected {cmd.a_bytes} activation bytes, got {len(data)}"
            )
        if len(scales) != cmd.sa_bytes:
            raise ValueError(
                f"expected {cmd.sa_bytes} activation scale bytes, got {len(scales)}"
            )
        self.device.write(cmd.a_base, data)
        self.device.write(cmd.sa_base, scales)

    def load_weights(
        self,
        cmd: Command,
        data: bytes | bytearray | memoryview,
        scales: bytes | bytearray | memoryview,
    ) -> None:
        if len(data) != cmd.b_bytes:
            raise ValueError(f"expected {cmd.b_bytes} weight bytes, got {len(data)}")
        if len(scales) != cmd.sb_bytes:
            raise ValueError(
                f"expected {cmd.sb_bytes} weight scale bytes, got {len(scales)}"
            )
        self.device.write(cmd.b_base, data)
        self.device.write(cmd.sb_base, scales)

    def dispatch(self, cmd: Command) -> list[Command]:
        shards = cmd.tc(self.cores) if self.tc else list(cmd.split(self.cores))
        self.device.execute(shards)
        return shards

    def get_result(self, cmd: Command) -> bytes:
        return self.device.read(cmd.c_base, cmd.c_bytes)

    def run(
        self,
        cmd: Command,
        activations: bytes | bytearray | memoryview,
        a_scales: bytes | bytearray | memoryview,
        *,
        weights: bytes | bytearray | memoryview | None = None,
        b_scales: bytes | bytearray | memoryview | None = None,
    ) -> bytes:
        """Load raw activations (and optional raw weights), pass descriptor, return raw FP24 bytes."""
        self.load_activations(cmd, activations, a_scales)
        if (weights is None) != (b_scales is None):
            raise ValueError(
                "weights and b_scales must both be provided or both omitted"
            )
        if weights is not None and b_scales is not None:
            self.load_weights(cmd, weights, b_scales)
        self.dispatch(cmd)
        return self.get_result(cmd)
