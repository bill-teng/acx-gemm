// AXI4 signals between a master and memory, named as on the bus. Sizes and other fixed fields are
// tied off in Verilog. The bits of a read's ID are the bank it fills, whether it reads scales, and
// whether they are for the weights. Every write is a single beat.

pub struct MasterIn {
    arready: bool,
    rvalid: bool,
    rdata: uN[256],
    rresp: u2,
    rlast: bool,
    rid: u3,
    awready: bool,
    wready: bool,
    bvalid: bool,
    bresp: u2,
}

pub struct MasterOut {
    arvalid: bool,
    araddr: u64,
    arlen: u8,
    arid: u3,
    rready: bool,
    awvalid: bool,
    awaddr: u64,
    wvalid: bool,
    wdata: uN[256],
    wstrb: u32,
    bready: bool,
}

// Several TCs can make the same read, which DDR4 then serves once. TCs that share reads make them
// in the same order, and a TC takes part in every shared read of the TCs after it.
pub struct Sharing {
    sharers: u6,  // The first TCs, which all make this read, or 0 if only one TC makes it
    absent: bool,  // This TC has failed and makes no more reads
}
