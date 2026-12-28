// DDR4 Direct Connect (UG096). The 16 clients below are internal fabric channels,
// each shared by two TCs. Only the 512-bit master reaches the DDR controller.
type Half = uN[256];
type Line = uN[512];

pub struct MasterOut {
    arvalid: bool,
    araddr: u64,
    arlen: u8,
    rready: bool,
    awvalid: bool,
    awaddr: u64,
    wvalid: bool,
    wdata: Half,
    wstrb: u32,
    bready: bool,
}

pub struct MasterIn {
    arready: bool,
    rvalid: bool,
    rdata: Half,
    rresp: u2,
    rlast: bool,
    awready: bool,
    wready: bool,
    bvalid: bool,
    bresp: u2,
}

pub struct DcIn {
    arready: bool,
    rvalid: bool,
    rdata: Line,
    rresp: u2,
    rlast: bool,
    awready: bool,
    wready: bool,
    bvalid: bool,
    bresp: u2,
}

pub struct DcOut {
    arvalid: bool,
    araddr: u40,
    rready: bool,
    awvalid: bool,
    awaddr: u40,
    wvalid: bool,
    wdata: Line,
    wstrb: u64,
    bready: bool,
}

const IDLE = u4:0;
const DC_AR = u4:1;
const DC_R = u4:2;
const CLIENT_R = u4:3;
const DC_AW_W = u4:4;
const DC_B = u4:5;
const CLIENT_B = u4:6;

// Exact width = 628 bits to match tc_array.v.in.
pub struct DCState {
    phase: u4,
    client: u4,
    addr: u40,
    pair: bool,
    data: Line,
    mask: u64,
    resp: u2,
    half: bool,
}

fn find_client(requests: MasterOut[16], start: u4) -> (bool, u4, MasterOut) {
    unroll_for! (k, (found, idx, req)): (u32, (bool, u4, MasterOut)) in u32:0..u32:16 {
        let i = start + (k as u4);
        let q = requests[i];
        let want = q.arvalid || (q.awvalid && q.wvalid);
        if !found && want { (true, i, q) } else { (found, idx, req) }
    }((false, start, zero!<MasterOut>()))
}

pub fn direct(
    s: DCState, requests: MasterOut[16], dc: DcIn,
) -> (DCState, MasterIn[16], DcOut) {
    let (found, next_c, next_q) = find_client(requests, s.client);
    let q = requests[s.client];
    let hi = ((s.addr >> u40:5) as u1) as bool;

    let dc_out = DcOut {
        arvalid: s.phase == DC_AR,
        araddr: s.addr & !u40:63,
        rready: s.phase == DC_R,
        awvalid: s.phase == DC_AW_W && !s.half,
        awaddr: s.addr & !u40:63,
        wvalid: s.phase == DC_AW_W && !s.pair,
        wdata: s.data,
        wstrb: s.mask,
        bready: s.phase == DC_B,
    };

    let (ns, c_idx, c_reply) = match s.phase {
        IDLE => {
            if !found {
                (s, s.client, zero!<MasterIn>())
            } else if next_q.arvalid {
                let st = DCState {
                    phase: DC_AR,
                    client: next_c,
                    addr: next_q.araddr as u40,
                    pair: next_q.arlen != u8:0,
                    data: Line:0,
                    mask: u64:0,
                    resp: u2:0,
                    half: false,
                };
                (st, next_c, MasterIn { arready: true, ..zero!<MasterIn>() })
            } else {
                let w_hi = ((next_q.awaddr >> u64:5) as u1) as bool;
                let st = DCState {
                    phase: DC_AW_W,
                    client: next_c,
                    addr: next_q.awaddr as u40,
                    pair: false, // reused as w_done in DC_AW_W
                    data: if w_hi { (next_q.wdata as Line) << u32:256 } else { next_q.wdata as Line },
                    mask: if w_hi { (next_q.wstrb as u64) << u32:32 } else { next_q.wstrb as u64 },
                    resp: u2:0,
                    half: false, // reused as aw_done in DC_AW_W
                };
                (st, next_c, MasterIn { awready: true, wready: true, ..zero!<MasterIn>() })
            }
        },
        DC_AR => {
            let ns = if dc.arready { DCState { phase: DC_R, ..s } } else { s };
            (ns, s.client, zero!<MasterIn>())
        },
        DC_R => {
            let ns = if dc.rvalid {
                let r = if dc.rlast { dc.rresp } else { u2:2 };
                DCState { phase: CLIENT_R, data: dc.rdata, resp: r, ..s }
            } else {
                s
            };
            (ns, s.client, zero!<MasterIn>())
        },
        CLIENT_R => {
            let beat = if hi { (s.data >> u32:256) as Half } else { s.data as Half };
            let reply = MasterIn {
                rvalid: true, rdata: beat, rresp: s.resp, rlast: !s.pair, ..zero!<MasterIn>()
            };
            let ns = if !q.rready {
                s
            } else if s.pair {
                let next_addr = s.addr + u40:32;
                let same_line = (next_addr & !u40:63) == (s.addr & !u40:63);
                DCState {
                    phase: if same_line { CLIENT_R } else { DC_AR },
                    addr: next_addr,
                    pair: false,
                    ..s
                }
            } else {
                DCState { phase: IDLE, client: s.client + u4:1, ..zero!<DCState>() }
            };
            (ns, s.client, reply)
        },
        DC_AW_W => {
            let aw_ok = s.half || dc.awready;
            let w_ok = s.pair || dc.wready;
            let ns = if aw_ok && w_ok {
                DCState { phase: DC_B, half: false, pair: false, ..s }
            } else {
                DCState { half: aw_ok, pair: w_ok, ..s }
            };
            (ns, s.client, zero!<MasterIn>())
        },
        DC_B => {
            let ns = if dc.bvalid { DCState { phase: CLIENT_B, resp: dc.bresp, ..s } } else { s };
            (ns, s.client, zero!<MasterIn>())
        },
        _ => {
            let reply = MasterIn { bvalid: true, bresp: s.resp, ..zero!<MasterIn>() };
            let ns = if q.bready {
                DCState { phase: IDLE, client: s.client + u4:1, ..zero!<DCState>() }
            } else {
                s
            };
            (ns, s.client, reply)
        },
    };

    let replies = update(zero!<MasterIn[16]>(), c_idx, c_reply);
    (ns, replies, dc_out)
}
