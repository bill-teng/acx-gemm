import struct

import acx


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
    assert (descriptor.output, scales.output) == (0, 0)


def test_descriptor_output():
    for output in (1, 2):
        # The engine rejects 2, so tests must be able to send it.
        descriptor = acx.gemm_descriptor(1, 1, 1, False, output=output)
        assert descriptor.output == output
        assert struct.unpack_from("<6I", bytes(descriptor))[5] == output
