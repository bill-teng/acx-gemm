// Two TCs share a DDR4 endpoint. Each TC has two dedicated GDDR6 readers.
type Beat = uN[256];

pub struct MasterOut {
    arvalid: bool,
    araddr: u64,
    arlen: u8,
    rready: bool,
    awvalid: bool,
    awaddr: u64,
    wvalid: bool,
    wdata: Beat,
    wstrb: u32,
    bready: bool,
}

pub struct MasterIn {
    arready: bool,
    rvalid: bool,
    rdata: Beat,
    rresp: u2,
    rlast: bool,
    awready: bool,
    wready: bool,
    bvalid: bool,
    bresp: u2,
}

struct WeightState {
    active: bool,
    pair: bool,
    ar0_done: bool,
    ar1_done: bool,
    got0: bool,
}

// Total State width = 140 bits to match tc_array.v.in.
pub struct State {
    w0: WeightState,
    w1: WeightState,
    ddr_owner: bool,
    ddr_busy: u2,
    ddr_aw_done: bool,
    ddr_w_done: bool,
    pad: uN[125],
}

const DDR_IDLE = u2:0;
const DDR_READ = u2:1;
const DDR_WRITE = u2:2;

fn split_weight(
    ws: WeightState, q: MasterOut, w: bool, g0: MasterIn, g1: MasterIn,
) -> (WeightState, MasterIn, MasterOut, MasterOut) {
    let req = w && q.arvalid && !ws.active;
    let is_pair = q.arlen != u8:0;

    let ar0_vld = req && !ws.ar0_done;
    let ar1_vld = req && is_pair && !ws.ar1_done;
    let ar0_ok = ws.ar0_done || (ar0_vld && g0.arready);
    let ar1_ok = !is_pair || ws.ar1_done || (ar1_vld && g1.arready);
    let ar_done = req && ar0_ok && ar1_ok;

    let r0_phase = ws.active && !ws.got0;
    let r1_phase = ws.active && ws.got0;

    let r_vld = if r0_phase { g0.rvalid } else if r1_phase { g1.rvalid } else { false };
    let r_data = if r0_phase { g0.rdata } else { g1.rdata };
    let r_resp = if r0_phase {
        if g0.rlast { g0.rresp } else { u2:2 }
    } else {
        if g1.rlast { g1.rresp } else { u2:2 }
    };
    let r_last = if r0_phase { !ws.pair } else { true };
    let r_fire = r_vld && q.rready;

    let nws = if !ws.active {
        if ar_done {
            WeightState { active: true, pair: is_pair, ar0_done: false, ar1_done: false, got0: false }
        } else if req {
            WeightState { ar0_done: ar0_ok, ar1_done: is_pair && ar1_ok, ..ws }
        } else {
            ws
        }
    } else if r0_phase && r_fire {
        if ws.pair { WeightState { got0: true, ..ws } } else { zero!<WeightState>() }
    } else if r1_phase && r_fire {
        zero!<WeightState>()
    } else {
        ws
    };

    let p = MasterIn {
        arready: ar_done,
        rvalid: r_vld,
        rdata: r_data,
        rresp: r_resp,
        rlast: r_last,
        ..zero!<MasterIn>()
    };
    let o0 = MasterOut {
        arvalid: ar0_vld,
        araddr: if ar0_vld { q.araddr } else { u64:0 },
        arlen: u8:0,
        rready: r0_phase && q.rready,
        ..zero!<MasterOut>()
    };
    let o1 = MasterOut {
        arvalid: ar1_vld,
        araddr: if ar1_vld { q.araddr + u64:32 } else { u64:0 },
        arlen: u8:0,
        rready: r1_phase && q.rready,
        ..zero!<MasterOut>()
    };
    (nws, p, o0, o1)
}

fn ddr_req(q: MasterOut, w: bool) -> (bool, bool) {
    let rd = !w && q.arvalid;
    let wr = q.awvalid || q.wvalid;
    (rd, wr)
}

pub fn fabric(
    s: State,
    q0: MasterOut, q1: MasterOut,
    w0: bool, w1: bool,
    d: MasterIn,
    g0: MasterIn, g1: MasterIn, g2: MasterIn, g3: MasterIn,
) -> (State, MasterIn, MasterIn, MasterOut, MasterOut, MasterOut, MasterOut, MasterOut) {
    let (nw0, wp0, o0, o1) = split_weight(s.w0, q0, w0, g0, g1);
    let (nw1, wp1, o2, o3) = split_weight(s.w1, q1, w1, g2, g3);

    let (rd0, wr0) = ddr_req(q0, w0);
    let (rd1, wr1) = ddr_req(q1, w1);
    let any0 = rd0 || wr0;
    let any1 = rd1 || wr1;

    let sel = if s.ddr_busy != DDR_IDLE {
        s.ddr_owner
    } else if !s.ddr_owner {
        if any0 { false } else { any1 }
    } else {
        if any1 { true } else { !any0 }
    };

    let q = if sel { q1 } else { q0 };
    let w = if sel { w1 } else { w0 };
    let (rd, wr) = if sel { (rd1, wr1) } else { (rd0, wr0) };
    let active = (s.ddr_busy != DDR_IDLE) || rd || wr;

    let d_out = if !active {
        zero!<MasterOut>()
    } else if s.ddr_busy == DDR_READ {
        MasterOut { rready: q.rready, ..zero!<MasterOut>() }
    } else if s.ddr_busy == DDR_WRITE {
        MasterOut {
            awvalid: !s.ddr_aw_done && q.awvalid,
            awaddr: q.awaddr,
            wvalid: !s.ddr_w_done && q.wvalid,
            wdata: q.wdata,
            wstrb: q.wstrb,
            bready: q.bready,
            ..zero!<MasterOut>()
        }
    } else if rd {
        MasterOut {
            arvalid: !w && q.arvalid,
            araddr: q.araddr,
            arlen: q.arlen,
            rready: q.rready,
            ..zero!<MasterOut>()
        }
    } else {
        MasterOut {
            awvalid: q.awvalid,
            awaddr: q.awaddr,
            wvalid: q.wvalid,
            wdata: q.wdata,
            wstrb: q.wstrb,
            bready: q.bready,
            ..zero!<MasterOut>()
        }
    };

    let (nbusy, nowner, naw, nw) = match s.ddr_busy {
        DDR_IDLE => {
            if rd && d.arready {
                (DDR_READ, sel, false, false)
            } else if !rd && wr {
                let aw_ok = q.awvalid && d.awready;
                let w_ok = q.wvalid && d.wready;
                if aw_ok || w_ok {
                    (DDR_WRITE, sel, aw_ok, w_ok)
                } else {
                    (DDR_IDLE, s.ddr_owner, false, false)
                }
            } else {
                (DDR_IDLE, s.ddr_owner, false, false)
            }
        },
        DDR_READ => {
            if d.rvalid && q.rready && d.rlast {
                (DDR_IDLE, !sel, false, false)
            } else {
                (DDR_READ, sel, false, false)
            }
        },
        _ => {
            let aw_ok = s.ddr_aw_done || (q.awvalid && d.awready);
            let w_ok = s.ddr_w_done || (q.wvalid && d.wready);
            if d.bvalid && q.bready {
                (DDR_IDLE, !sel, false, false)
            } else {
                (DDR_WRITE, sel, aw_ok, w_ok)
            }
        },
    };

    let dp0 = if active && !sel {
        MasterIn {
            arready: d_out.arvalid && d.arready,
            rvalid: s.ddr_busy == DDR_READ && d.rvalid,
            rdata: d.rdata, rresp: d.rresp, rlast: d.rlast,
            awready: d_out.awvalid && d.awready,
            wready: d_out.wvalid && d.wready,
            bvalid: s.ddr_busy == DDR_WRITE && d.bvalid,
            bresp: d.bresp,
        }
    } else {
        zero!<MasterIn>()
    };
    let dp1 = if active && sel {
        MasterIn {
            arready: d_out.arvalid && d.arready,
            rvalid: s.ddr_busy == DDR_READ && d.rvalid,
            rdata: d.rdata, rresp: d.rresp, rlast: d.rlast,
            awready: d_out.awvalid && d.awready,
            wready: d_out.wvalid && d.wready,
            bvalid: s.ddr_busy == DDR_WRITE && d.bvalid,
            bresp: d.bresp,
        }
    } else {
        zero!<MasterIn>()
    };

    let p0 = MasterIn {
        arready: if w0 { wp0.arready } else { dp0.arready },
        rvalid: if s.w0.active { wp0.rvalid } else { dp0.rvalid },
        rdata: if s.w0.active { wp0.rdata } else { dp0.rdata },
        rresp: if s.w0.active { wp0.rresp } else { dp0.rresp },
        rlast: if s.w0.active { wp0.rlast } else { dp0.rlast },
        awready: dp0.awready, wready: dp0.wready, bvalid: dp0.bvalid, bresp: dp0.bresp,
    };
    let p1 = MasterIn {
        arready: if w1 { wp1.arready } else { dp1.arready },
        rvalid: if s.w1.active { wp1.rvalid } else { dp1.rvalid },
        rdata: if s.w1.active { wp1.rdata } else { dp1.rdata },
        rresp: if s.w1.active { wp1.rresp } else { dp1.rresp },
        rlast: if s.w1.active { wp1.rlast } else { dp1.rlast },
        awready: dp1.awready, wready: dp1.wready, bvalid: dp1.bvalid, bresp: dp1.bresp,
    };

    let ns = State {
        w0: nw0, w1: nw1,
        ddr_owner: nowner, ddr_busy: nbusy, ddr_aw_done: naw, ddr_w_done: nw,
        pad: uN[125]:0,
    };
    (ns, p0, p1, d_out, o0, o1, o2, o3)
}
