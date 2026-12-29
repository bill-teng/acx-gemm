// AXI4 signals between a master and memory, named as on the bus. IDs, sizes and other fixed fields
// are tied off in Verilog. Every write is a single beat.

pub struct Reply<BITS: u32> {
    arready: bool,
    rvalid: bool,
    rdata: uN[BITS],
    rresp: u2,
    rlast: bool,
    awready: bool,
    wready: bool,
    bvalid: bool,
    bresp: u2,
}

pub type MasterIn = Reply<u32:256>;

pub struct MasterOut {
    arvalid: bool,
    araddr: u64,
    arlen: u8,
    rready: bool,
    awvalid: bool,
    awaddr: u64,
    wvalid: bool,
    wdata: uN[256],
    wstrb: u32,
    bready: bool,
}
