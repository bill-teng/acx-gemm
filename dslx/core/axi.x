// AXI4 signals between a master and memory, named as on the bus. Sizes and other fixed fields are
// tied off in Verilog. The low bit of a read's ID tells whether it is for B. The others are the bank
// it fills and whether it reads scales if it is for A, and the Reader that has it if it is for B.
// Every write is a single beat.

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

// The signals of a TC's reader of B. Its data goes straight to the buffers, and all reads have ID 0.
pub struct ReaderIn {
    arready: bool,
    rvalid: bool,
    rresp: u2,
    rlast: bool,
}

pub struct ReaderOut {
    arvalid: bool,
    araddr: u64,
    arlen: u8,
}

// Several TCs can make the same read, which DDR4 then serves once. TCs that share reads make them
// in the same order, and a TC takes part in every shared read of the TCs after it.
pub struct Sharing {
    sharers: u6,  // The first TCs, which all make this read, or 0 if only one TC makes it
    absent: bool,  // This TC has failed and makes no more reads
}
