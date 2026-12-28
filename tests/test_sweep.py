from bench.sweep import explore


def test_traffic_matches_two_output_tile():
    # Decode reads its one shared scale beat once. Prefill has one tile per column.
    for mode, rows, read_bytes in (("decode", 1, 28704), ("prefill", 2, 61440)):
        entry = next(
            x for x in explore(mode, (rows, 128, 128)) if x[1:6] == (1, 1, 2, 2, 1)
        )
        assert entry[8:10] == (read_bytes, 4352 * rows)
