// An MXINT8 block is 32 int8 values with one scale byte, the largest exponent field of its
// values as FP32. A block with a NaN or infinity has scale 255.

// The type of an input word, which sits in the low bits of a u32.
pub enum Format : u2 {
    FP24 = 0,
    FP32 = 1,
    BF16 = 2,
    FP16 = 3,
}

// FP16 has 5 exponent bits, so its subnormals are normal numbers in FP32.
fn widen_fp16(word: u16) -> u32 {
    let sign = word[15:16];
    let exponent = word[10:15];
    let fraction = word[0:10];
    let zeros = clz(fraction);
    let (wide_exponent, wide_fraction) = if exponent == u5:31 {
        (u8:255, fraction)
    } else if exponent != u5:0 {
        ((exponent as u8) + u8:112, fraction)
    } else if fraction == u10:0 {
        (u8:0, u10:0)
    } else {
        // The leading 1 of a subnormal becomes the hidden bit.
        (u8:112 - (zeros as u8), fraction << (zeros + u10:1))
    };
    sign ++ wide_exponent ++ wide_fraction ++ u13:0
}

// The FP32 bits with the same value as a word. An FP24 word with exponent 0 gives 0.
pub fn widen(word: u32, format: Format) -> u32 {
    match format {
        Format::FP24 => if word[15:23] == u8:0 { u32:0 } else { word << u32:8 },
        Format::FP32 => word,
        Format::BF16 => word << u32:16,
        Format::FP16 => widen_fp16(word as u16),
    }
}

// Returns value / 2^(scale - 133) for the FP32 bits of a value, rounded to nearest even and
// clamped to -127..127. Any word gives 0 when scale is 255. Otherwise scale must be at least
// the exponent of word.
pub fn round_fp32(word: u32, scale: u8) -> u8 {
    let sign = word[31:32];
    let exponent = word[23:31];
    let hidden = exponent != u8:0;
    // A subnormal has the weight of exponent 1.
    let weight = if hidden { exponent } else { u8:1 };
    // This is 0 only for a subnormal or zero in a block with scale 0.
    let shift = scale + u8:1 - weight;
    // A larger shift leaves less than a half, which rounds to 0.
    if scale == u8:255 || shift > u8:8 {
        u8:0
    } else {
        // The 8 bits below the significand keep every bit that the shift moves out.
        let shifted = (hidden ++ word[0:23] ++ u8:0) >> shift;
        let kept = shifted[24:31];
        let half = shifted[23:24];
        let sticky = shifted[0:23] != u23:0;
        let up = half && (sticky || (kept as u1)) && kept != u7:127;
        let magnitude = (kept + (up as u7)) as u8;
        if sign { -magnitude } else { magnitude }
    }
}

// round_fp32 of an FP24 word.
pub fn to_int8(word: u24, scale: u8) -> u8 {
    round_fp32(widen(word as u32, Format::FP24), scale)
}

// Returns the exponent field that a word adds to the scale of its block, and its int8.
pub fn convert(word: u32, format: Format, scale: u8) -> (u8, u8) {
    let wide = widen(word, format);
    (wide[23:31], round_fp32(wide, scale))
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

#[test]
fn widen_test() {
    assert_eq(widen(u32:0xbf8001, Format::FP24), u32:0xbf800100);
    // FP24 subnormals and negative zero become 0.
    assert_eq(widen(u32:0x007fff, Format::FP24), u32:0);
    assert_eq(widen(u32:0x800000, Format::FP24), u32:0);
    assert_eq(widen(u32:0x80000001, Format::FP32), u32:0x80000001);
    assert_eq(widen(u32:0x007f, Format::BF16), u32:0x007f0000);
    assert_eq(widen(u32:0xffc1, Format::BF16), u32:0xffc10000);
    // The smallest and largest FP16 subnormals, the smallest normal and the largest finite.
    assert_eq(widen(u32:0x0001, Format::FP16), u32:0x33800000);
    assert_eq(widen(u32:0x83ff, Format::FP16), u32:0xb87fc000);
    assert_eq(widen(u32:0x0400, Format::FP16), u32:0x38800000);
    assert_eq(widen(u32:0x7bff, Format::FP16), u32:0x477fe000);
    assert_eq(widen(u32:0x8000, Format::FP16), u32:0x80000000);
    assert_eq(widen(u32:0xfc00, Format::FP16), u32:0xff800000);
    assert_eq(widen(u32:0x7e00, Format::FP16), u32:0x7fc00000)
}

#[test]
fn fp24_format_test() {
    let f = Format::FP24;
    assert_eq(convert(u32:0x3f8000, f, u8:127), (u8:127, u8:64));  // 1.0
    assert_eq(convert(u32:0x007fff, f, u8:0), (u8:0, u8:0));
    assert_eq(convert(u32:0x7f8000, f, u8:255), (u8:255, u8:0))
}

#[test]
fn fp32_format_test() {
    let f = Format::FP32;
    assert_eq(convert(u32:0x3f800000, f, u8:127), (u8:127, u8:64));  // 1.0
    // 64.5 and 65.5 are ties.
    assert_eq(convert(u32:0x3f810000, f, u8:127), (u8:127, u8:64));
    assert_eq(convert(u32:0x3f830000, f, u8:127), (u8:127, u8:66));
    // Just above 64.5 and just below 65.5, which become ties if rounded to FP24 first.
    assert_eq(convert(u32:0x3f810001, f, u8:127), (u8:127, u8:65));
    assert_eq(convert(u32:0x3f82ffff, f, u8:127), (u8:127, u8:65));
    assert_eq(convert(u32:0x3fff0000, f, u8:127), (u8:127, u8:127));  // 127.5 clamps
    assert_eq(convert(u32:0xbfff0000, f, u8:127), (u8:127, u8:0x81));
    assert_eq(convert(u32:0x80000000, f, u8:127), (u8:0, u8:0));
    assert_eq(convert(u32:0x7f800000, f, u8:255), (u8:255, u8:0));
    assert_eq(convert(u32:0xff800000, f, u8:255), (u8:255, u8:0));
    assert_eq(convert(u32:0x7f800001, f, u8:255), (u8:255, u8:0))  // NaN
}

#[test]
fn fp32_subnormal_test() {
    let f = Format::FP32;
    // With scale 0 a unit is 0x010000.
    assert_eq(convert(u32:0x010000, f, u8:0), (u8:0, u8:1));
    assert_eq(convert(u32:0x008000, f, u8:0), (u8:0, u8:0));
    assert_eq(convert(u32:0x008001, f, u8:0), (u8:0, u8:1));
    assert_eq(convert(u32:0x018000, f, u8:0), (u8:0, u8:2));
    assert_eq(convert(u32:0x807fffff, f, u8:0), (u8:0, u8:0x81));
    // With scale 1 a unit is 0x020000.
    assert_eq(convert(u32:0x020000, f, u8:1), (u8:0, u8:1));
    assert_eq(convert(u32:0x010000, f, u8:1), (u8:0, u8:0));
    assert_eq(convert(u32:0x030000, f, u8:1), (u8:0, u8:2));
    assert_eq(convert(u32:0x807fffff, f, u8:1), (u8:0, u8:0xc0))
}

#[test]
fn bf16_format_test() {
    let f = Format::BF16;
    assert_eq(convert(u32:0x3f80, f, u8:127), (u8:127, u8:64));  // 1.0
    assert_eq(convert(u32:0x3f81, f, u8:127), (u8:127, u8:64));
    assert_eq(convert(u32:0x3f83, f, u8:127), (u8:127, u8:66));
    assert_eq(convert(u32:0x3fff, f, u8:127), (u8:127, u8:127));
    assert_eq(convert(u32:0xbfff, f, u8:127), (u8:127, u8:0x81));
    assert_eq(convert(u32:0x8000, f, u8:127), (u8:0, u8:0));
    assert_eq(convert(u32:0x7f80, f, u8:255), (u8:255, u8:0));
    assert_eq(convert(u32:0x7fc0, f, u8:255), (u8:255, u8:0));
    // Subnormals. With scale 0 the int8 is the fraction.
    assert_eq(convert(u32:0x0001, f, u8:0), (u8:0, u8:1));
    assert_eq(convert(u32:0x807f, f, u8:0), (u8:0, u8:0x81));
    assert_eq(convert(u32:0x0001, f, u8:1), (u8:0, u8:0));
    assert_eq(convert(u32:0x0003, f, u8:1), (u8:0, u8:2));
    assert_eq(convert(u32:0x007f, f, u8:1), (u8:0, u8:64))
}

#[test]
fn fp16_format_test() {
    let f = Format::FP16;
    assert_eq(convert(u32:0x3c00, f, u8:127), (u8:127, u8:64));  // 1.0
    assert_eq(convert(u32:0x3c08, f, u8:127), (u8:127, u8:64));
    assert_eq(convert(u32:0x3c18, f, u8:127), (u8:127, u8:66));
    assert_eq(convert(u32:0x3ff8, f, u8:127), (u8:127, u8:127));
    assert_eq(convert(u32:0xbff8, f, u8:127), (u8:127, u8:0x81));
    assert_eq(convert(u32:0x8000, f, u8:127), (u8:0, u8:0));
    assert_eq(convert(u32:0x7c00, f, u8:255), (u8:255, u8:0));
    assert_eq(convert(u32:0x7e00, f, u8:255), (u8:255, u8:0));
    // The smallest and largest subnormals, each with its own exponent field as the scale.
    assert_eq(convert(u32:0x0001, f, u8:103), (u8:103, u8:64));
    assert_eq(convert(u32:0x8001, f, u8:103), (u8:103, u8:0xc0));
    assert_eq(convert(u32:0x03ff, f, u8:112), (u8:112, u8:127))  // 127.875
}
