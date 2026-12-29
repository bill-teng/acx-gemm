// Two TCs share a DDR4 endpoint. Each TC has two dedicated GDDR6 readers.
import axi;

type MasterIn = axi::MasterIn;
type MasterOut = axi::MasterOut;

struct WeightState {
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
    ddr_busy: bool,
    pad: uN[130],
}

fn read_request(arvalid: bool, addr: u64, rready: bool) -> MasterOut {
    MasterOut {
        arvalid, araddr: if arvalid { addr } else { u64:0 }, rready,
        ..zero!<MasterOut>()
    }
}

// Serves one TC's weight reads from its two readers, and passes on the DDR4 replies in `ddr`.
fn split_weight(
    ws: WeightState, q: MasterOut, w: bool, g0: MasterIn, g1: MasterIn, ddr: MasterIn,
) -> (WeightState, MasterIn, MasterOut, MasterOut) {
    let active = ws.ar0_done && (ws.ar1_done || !ws.pair);
    let req = w && q.arvalid && !active;
    let is_pair = q.arlen != u8:0;

    let ar0_vld = req && !ws.ar0_done;
    let ar1_vld = req && is_pair && !ws.ar1_done;
    let ar0_ok = ws.ar0_done || g0.arready;
    let ar1_ok = !is_pair || ws.ar1_done || g1.arready;
    let ar_done = req && ar0_ok && ar1_ok;

    let rready = active && q.rready;
    let reader = if ws.got0 { g1 } else { g0 };
    let r_fire = rready && reader.rvalid;
    let last = ws.got0 || !ws.pair;

    let nws = if req {
        WeightState { pair: is_pair, ar0_done: ar0_ok, ar1_done: is_pair && ar1_ok, ..ws }
    } else if r_fire {
        if last { zero!<WeightState>() } else { WeightState { got0: true, ..ws } }
    } else {
        ws
    };

    let p = if active {
        MasterIn {
            rvalid: reader.rvalid,
            rdata: reader.rdata,
            rresp: if reader.rlast { reader.rresp } else { u2:2 },
            rlast: last,
            ..ddr
        }
    } else {
        MasterIn { arready: ar_done || ddr.arready, ..ddr }
    };
    let o0 = read_request(ar0_vld, q.araddr, rready && !ws.got0);
    let o1 = read_request(ar1_vld, q.araddr + u64:32, rready && ws.got0);
    (nws, p, o0, o1)
}

pub fn fabric(
    s: State,
    q0: MasterOut, q1: MasterOut,
    w0: bool, w1: bool,
    d: MasterIn,
    g0: MasterIn, g1: MasterIn, g2: MasterIn, g3: MasterIn,
) -> (State, MasterIn, MasterIn, MasterOut, MasterOut, MasterOut, MasterOut, MasterOut) {
    let any0 = (!w0 && q0.arvalid) || q0.awvalid || q0.wvalid;
    let any1 = (!w1 && q1.arvalid) || q1.awvalid || q1.wvalid;

    // Keep the owner on a tie or while a transaction is in flight.
    let sel = if !s.ddr_busy && any0 != any1 { any1 } else { s.ddr_owner };
    let q = if sel { q1 } else { q0 };
    let active = s.ddr_busy || any0 || any1;
    let d_out = if active { q } else { zero!<MasterOut>() };

    // The DDR4 arbiter answers only the pair it serves, and takes a write's address and data at
    // once.
    let done = (d.rvalid && q.rready && d.rlast) || (d.bvalid && q.bready);
    let (ddr_busy, ddr_owner) = if done {
        (false, !sel)
    } else if d.arready || d.awready || d.wready {
        (true, sel)
    } else {
        (s.ddr_busy, s.ddr_owner)
    };

    let d0 = if active && !sel { d } else { zero!<MasterIn>() };
    let d1 = if active && sel { d } else { zero!<MasterIn>() };
    let (nw0, p0, o0, o1) = split_weight(s.w0, q0, w0, g0, g1, d0);
    let (nw1, p1, o2, o3) = split_weight(s.w1, q1, w1, g2, g3, d1);

    let ns = State { w0: nw0, w1: nw1, ddr_owner, ddr_busy, pad: uN[130]:0 };
    (ns, p0, p1, d_out, o0, o1, o2, o3)
}
