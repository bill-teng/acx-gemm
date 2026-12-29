// DDR4 Direct Connect (UG096). The 16 clients below are internal fabric channels,
// each shared by two TCs. Only the 512-bit master reaches the DDR controller.
import axi;

type MasterIn = axi::MasterIn;
type MasterOut = axi::MasterOut;
type Half = uN[256];
type Line = uN[512];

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
const CLIENT_B = u4:5;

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

fn find_client(requests: MasterOut[16], start: u4) -> (bool, u4) {
    unroll_for! (k, (found, idx)): (u32, (bool, u4)) in u32:0..u32:16 {
        let i = start + (k as u4);
        let q = requests[i];
        let want = q.arvalid || (q.awvalid && q.wvalid);
        if !found && want { (true, i) } else { (found, idx) }
    }((false, start))
}

pub fn ddr4_arbiter(
    s: DCState, requests: MasterOut[16], dc: axi::Reply<u32:512>,
) -> (DCState, MasterIn[16], DcOut) {
    let (found, next_c) = find_client(requests, s.client);
    let accept = s.phase == IDLE && found;
    let client = if accept { next_c } else { s.client };
    let q = requests[client];
    let hi = s.addr[5:6];
    let line_addr = s.addr & !u40:63;

    let dc_out = DcOut {
        arvalid: s.phase == DC_AR,
        araddr: line_addr,
        rready: s.phase == DC_R,
        awvalid: s.phase == DC_AW_W && !s.half,
        awaddr: line_addr,
        wvalid: s.phase == DC_AW_W && !s.pair,
        wdata: s.data,
        wstrb: s.mask,
        bready: s.phase == DC_AW_W && s.half && s.pair,
    };

    let done_st = DCState { phase: IDLE, client: s.client + u4:1, ..zero!<DCState>() };
    let ns = match s.phase {
        IDLE => if !found {
            s
        } else if q.arvalid {
            DCState {
                phase: DC_AR,
                client,
                addr: q.araddr as u40,
                pair: q.arlen != u8:0,
                ..zero!<DCState>()
            }
        } else {
            let w_hi = q.awaddr[5:6];
            DCState {
                phase: DC_AW_W,
                client,
                addr: q.awaddr as u40,
                // pair/half are reused as w_done/aw_done in DC_AW_W. With both set, it waits for
                // the response.
                data: (q.wdata as Line) << ((w_hi as u32) << u32:8),
                mask: (q.wstrb as u64) << ((w_hi as u32) << u32:5),
                ..zero!<DCState>()
            }
        },
        DC_AR => if dc.arready { DCState { phase: DC_R, ..s } } else { s },
        DC_R => if dc.rvalid {
            DCState {
                phase: CLIENT_R, data: dc.rdata,
                resp: if dc.rlast { dc.rresp } else { u2:2 }, ..s
            }
        } else {
            s
        },
        CLIENT_R => if !q.rready {
            s
        } else if s.pair {
            DCState {
                phase: if !hi { CLIENT_R } else { DC_AR },
                addr: s.addr + u40:32,
                pair: false,
                ..s
            }
        } else {
            done_st
        },
        DC_AW_W => if !dc_out.bready {
            DCState { half: s.half || dc.awready, pair: s.pair || dc.wready, ..s }
        } else if dc.bvalid {
            DCState { phase: CLIENT_B, resp: dc.bresp, ..s }
        } else {
            s
        },
        _ => if q.bready { done_st } else { s },
    };

    let is_r = s.phase == CLIENT_R;
    let is_b = s.phase >= CLIENT_B;
    let c_reply = MasterIn {
        arready: accept && q.arvalid,
        rvalid: is_r,
        rdata: if is_r { (s.data >> ((hi as u32) << u32:8)) as Half } else { Half:0 },
        rresp: if is_r { s.resp } else { u2:0 },
        rlast: is_r && !s.pair,
        awready: accept && !q.arvalid,
        wready: accept && !q.arvalid,
        bvalid: is_b,
        bresp: if is_b { s.resp } else { u2:0 },
    };

    let replies = update(zero!<MasterIn[16]>(), client, c_reply);
    (ns, replies, dc_out)
}
