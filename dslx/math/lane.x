// MXINT8 blocks are little-endian. FP24 has one sign, eight exponent and 15 fraction bits.
const QNAN = u24:0x7fc000;
const INF = u24:0x7f8000;

// exp20 is the biased exponent at bit 20 of magnitude. Normalize once,
// then use the five low bits to round the retained 16 bits to nearest even.
fn pack(sign: u1, magnitude: u21, exp20: s11) -> u24 {
    let shift = clz(magnitude) as u5;
    let norm = magnitude << shift;
    let retained = (norm >> u32:5) as u17;
    let tail = norm as u5;
    let inc = (tail > u5:16) || ((tail == u5:16) && (retained as u1));
    let rounded = retained + (inc as u17);
    let carry = (rounded >> u32:16) as u1;
    let exp = exp20 - (shift as s11) + (carry as s11);
    if magnitude == u21:0 || exp <= s11:0 {
        u24:0
    } else if exp >= s11:255 {
        sign ++ u8:255 ++ u15:0
    } else {
        sign ++ (exp as u8) ++ (rounded as u15)
    }
}

fn fp24_add(x: u24, y: u24) -> u24 {
    let (hi, lo) = if (x as u23) >= (y as u23) { (x, y) } else { (y, x) };
    let hi_exp = (hi >> u32:15) as u8;
    let lo_exp = (lo >> u32:15) as u8;
    let sign = (hi >> u32:23) as u1;
    let subtract = sign != ((lo >> u32:23) as u1);

    // Retain guard, round and sticky bits during alignment. For large
    // differences the smaller operand contributes only a sticky bit.
    let a = u2:1 ++ (hi as u15) ++ u3:0;
    let b = u2:1 ++ (lo as u15) ++ u3:0;
    let gap = hi_exp - lo_exp;
    let shifted = b >> gap;
    let sticky = (shifted << gap) != b;
    let aligned = shifted | (sticky as u20);
    let mag = if subtract { a - aligned } else { a + aligned };

    if (hi as u23) > (INF as u23) || (subtract && lo_exp == u8:255) {
        QNAN
    } else if hi_exp == u8:0 {
        u24:0
    } else if hi_exp == u8:255 || lo_exp == u8:0 {
        hi
    } else {
        pack(sign, mag as u21, (hi_exp as s11) + s11:2)
    }
}

pub fn lane(a: uN[256], b: uN[256], sa: u8, sb: u8, acc: u24) -> u24 {
    let sum = for (i, partial): (u32, s21) in u32:0..u32:32 {
        let x = (a >> (i * u32:8)) as s8;
        let y = (b >> (i * u32:8)) as s8;
        let product = (x as s16) * (y as s16);
        partial + (product as s21)
    }(s21:0);
    let sign = sum < s21:0;
    let mag = if sign { -sum } else { sum };
    // sum * 2^(sa+sb-266), with +127 bias and +20 for the top bit.
    let exp20 = (sa as s11) + (sb as s11) - s11:119;
    let block = if sa == u8:255 || sb == u8:255 {
        QNAN
    } else {
        pack(sign, mag as u21, exp20)
    };
    fp24_add(block, acc)
}

#[test]
fn lane_test() {
    let ones = uN[256]:0x4040404040404040404040404040404040404040404040404040404040404040;
    let neg = ones << u32:1;
    assert_eq(lane(ones, ones, u8:127, u8:127, u24:0), u24:0x420000);
    assert_eq(lane(neg, neg, u8:127, u8:127, u24:0), u24:0x430000);
    assert_eq(lane(neg, ones, u8:127, u8:127, u24:0x428000), u24:0);
    // 1 + 2^-16 and (1 + 2^-15) + 2^-16 select opposite tie directions.
    let one = uN[256]:64;
    assert_eq(lane(one, one, u8:111, u8:127, u24:0x3f8000), u24:0x3f8000);
    assert_eq(lane(one, one, u8:111, u8:127, u24:0x3f8001), u24:0x3f8002);
    // A dot of 65537 rounds to 65536. Adding 1 ties again. A fused
    // implementation would incorrectly return 65538.
    let five = uN[256]:0x0180808080;
    assert_eq(lane(five, five, u8:133, u8:133, u24:0x3f8000), u24:0x478000);
    assert_eq(lane(five, uN[256]:0x0380808080, u8:133, u8:133, u24:0), u24:0x478002);
    // One unit in the lowest place survives near cancellation.
    assert_eq(lane(one, one, u8:127, u8:127, u24:0xbf8001), u24:0xb80000);
    assert_eq(lane(one, one, u8:0, u8:127, u24:0), u24:0);
    assert_eq(lane(one, one, u8:254, u8:128, u24:0), INF);
    assert_eq(lane(one, one, u8:254, u8:128, u24:0xff8000), QNAN);
    assert_eq(lane(one, one, u8:255, u8:127, u24:0), QNAN)
}
