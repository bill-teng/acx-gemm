// FP24 has one sign, eight exponent and 15 fraction bits. This is the part of the MAC that
// no Achronix macro does. rtl/mac.v.in connects it between the MLP72 macros.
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

// dots holds the signed dot products of four 8-byte groups, 19 bits each. Returns the two
// ACX_FP_ADD operands, then bypass and special. That macro has no NaN, so special replaces
// its sum when either operand has exponent 255.
pub fn mac_fabric(dots: uN[76], sa: u8, sb: u8, acc: u24) -> (u24, u24, u1, u24) {
    let sum = for (i, partial): (u32, s21) in u32:0..u32:4 {
        partial + (((dots >> (i * u32:19)) as s19) as s21)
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
    let block_max = (block >> u32:15) as u8 == u8:255;
    let acc_max = (acc >> u32:15) as u8 == u8:255;
    let opposite = block_max && acc_max && ((block ^ acc) >> u32:23) as u1;
    let special = if (block as u23) > (INF as u23) || (acc as u23) > (INF as u23) || opposite {
        QNAN
    } else if block_max {
        block
    } else {
        acc
    };
    (block, acc, block_max || acc_max, special)
}

// Four equal dot products.
fn quad(dot: s19) -> uN[76] {
    let group = dot as uN[19];
    group ++ group ++ group ++ group
}

#[test]
fn block_test() {
    // 32 products of 64 * 64, -128 * -128 and -128 * 64.
    assert_eq(mac_fabric(quad(s19:32768), u8:127, u8:127, u24:0), (u24:0x420000, u24:0, u1:0, u24:0));
    assert_eq(mac_fabric(quad(s19:131072), u8:127, u8:127, u24:0).0, u24:0x430000);
    assert_eq(mac_fabric(quad(s19:-65536), u8:127, u8:127, u24:0).0, u24:0xc28000);
    // Both 65537 and 65539 are ties, which go to opposite directions.
    assert_eq(mac_fabric(uN[76]:65537, u8:133, u8:133, u24:0).0, u24:0x478000);
    assert_eq(mac_fabric(uN[76]:65539, u8:133, u8:133, u24:0).0, u24:0x478002);
    assert_eq(mac_fabric(uN[76]:4096, u8:0, u8:127, u24:0).0, u24:0)
}

#[test]
fn special_test() {
    let dots = uN[76]:4096;
    assert_eq(mac_fabric(dots, u8:254, u8:128, u24:0), (INF, u24:0, u1:1, INF));
    assert_eq(mac_fabric(dots, u8:254, u8:128, INF).3, INF);
    assert_eq(mac_fabric(dots, u8:254, u8:128, u24:0xff8000).3, QNAN);
    assert_eq(mac_fabric(dots, u8:255, u8:127, u24:0), (QNAN, u24:0, u1:1, QNAN));
    assert_eq(mac_fabric(dots, u8:127, u8:255, INF).3, QNAN);
    assert_eq(mac_fabric(dots, u8:127, u8:127, u24:0xff8000).2, u1:1);
    assert_eq(mac_fabric(dots, u8:127, u8:127, u24:0xff8000).3, u24:0xff8000);
    assert_eq(mac_fabric(dots, u8:127, u8:127, u24:0x7f8001).3, QNAN)
}
