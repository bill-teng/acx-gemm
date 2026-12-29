// An MXINT8 block is 32 int8 values with one scale byte, the largest FP24 exponent field
// in the block. A block with a NaN or infinity has scale 255.

// Returns word / 2^(scale - 133), rounded to nearest even and clamped to -127..127. A word
// with exponent 0 gives 0, and so does any word when scale is 255. Otherwise scale must be
// at least the exponent of word.
pub fn to_int8(word: u24, scale: u8) -> u8 {
    let sign = (word >> u32:23) as u1;
    let exponent = (word >> u32:15) as u8;
    let difference = scale - exponent;
    // A larger difference leaves less than a half, which rounds to 0.
    if scale == u8:255 || exponent == u8:0 || difference > u8:7 {
        u8:0
    } else {
        // The 8 bits below the significand keep every bit that the shift moves out.
        let shifted = (u1:1 ++ (word as u15) ++ u8:0) >> difference;
        let kept = (shifted >> u32:17) as u7;
        let half = (shifted >> u32:16) as u1;
        let sticky = (shifted as u16) != u16:0;
        let up = half && (sticky || (kept as u1)) && kept != u7:127;
        let magnitude = (kept + (up as u7)) as u8;
        if sign { -magnitude } else { magnitude }
    }
}

#[test]
fn rounding_test() {
    assert_eq(to_int8(u24:0x3f8000, u8:127), u8:64);  // 1.0
    assert_eq(to_int8(u24:0xbf8000, u8:127), u8:0xc0);  // -1.0
    // 64.5 and 65.5 are ties, which go to opposite directions.
    assert_eq(to_int8(u24:0x3f8100, u8:127), u8:64);
    assert_eq(to_int8(u24:0x3f8300, u8:127), u8:66);
    assert_eq(to_int8(u24:0xbf8100, u8:127), u8:0xc0);
    assert_eq(to_int8(u24:0xbf8300, u8:127), u8:0xbe);
    // Just below and just above 64.5.
    assert_eq(to_int8(u24:0x3f80ff, u8:127), u8:64);
    assert_eq(to_int8(u24:0x3f8101, u8:127), u8:65)
}

#[test]
fn clamp_test() {
    // 127, then 127.5 and the largest significand, which both round to 128.
    assert_eq(to_int8(u24:0x3ffe00, u8:127), u8:127);
    assert_eq(to_int8(u24:0x3fff00, u8:127), u8:127);
    assert_eq(to_int8(u24:0x3fffff, u8:127), u8:127);
    assert_eq(to_int8(u24:0xbfff00, u8:127), u8:0x81);
    assert_eq(to_int8(u24:0xbfffff, u8:127), u8:0x81)
}

#[test]
fn small_value_test() {
    // Differences of 6, 7 and 8 from the scale. 0.5 is a tie that goes to 0.
    assert_eq(to_int8(u24:0x3cc000, u8:127), u8:2);  // 1.5
    assert_eq(to_int8(u24:0x3c0000, u8:127), u8:0);  // 0.5
    assert_eq(to_int8(u24:0x3c0001, u8:127), u8:1);
    assert_eq(to_int8(u24:0xbc0001, u8:127), u8:0xff);
    assert_eq(to_int8(u24:0x3bffff, u8:127), u8:0);  // Just under 0.5
    assert_eq(to_int8(u24:0x008000, u8:254), u8:0)
}

#[test]
fn special_test() {
    // Zero, negative zero and subnormals.
    assert_eq(to_int8(u24:0x000000, u8:127), u8:0);
    assert_eq(to_int8(u24:0x800000, u8:127), u8:0);
    assert_eq(to_int8(u24:0x000000, u8:0), u8:0);
    assert_eq(to_int8(u24:0x007fff, u8:1), u8:0);
    assert_eq(to_int8(u24:0x807fff, u8:0), u8:0);
    // NaN, both infinities, and a finite word in their block.
    assert_eq(to_int8(u24:0x7fc000, u8:255), u8:0);
    assert_eq(to_int8(u24:0x7f8000, u8:255), u8:0);
    assert_eq(to_int8(u24:0xff8000, u8:255), u8:0);
    assert_eq(to_int8(u24:0x3f8000, u8:255), u8:0);
    // The smallest and the largest exponent of a finite number.
    assert_eq(to_int8(u24:0x008000, u8:1), u8:64);
    assert_eq(to_int8(u24:0x808000, u8:1), u8:0xc0);
    assert_eq(to_int8(u24:0x7f0000, u8:254), u8:64);
    assert_eq(to_int8(u24:0xff7fff, u8:254), u8:0x81)
}
