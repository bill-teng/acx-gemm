// DDR4 Direct Connect (UG096). The 16 clients below are internal fabric channels,
// each shared by two TCs. Only the 512-bit master reaches the DDR controller.
// Up to 64 reads and 64 writes are in flight. All use ID 0, so they finish in order.
type Half = uN[256];
type Line = uN[512];

// What a pair of TCs asks for. A read covers one line, or half of one.
pub struct Request {
    arvalid: bool, araddr: u40, whole_line: bool, arid: u3, ar_tc: u1,
    rready: bool,
    wvalid: bool, awaddr: u40, wdata: Half, wstrb: u32, w_tc: u1,
}

pub struct Grant {
    arready: bool,
    rvalid: bool,
    wready: bool,
    bvalid: bool,
}

// A line on its way to a TC. `high` picks the half to deliver if it is not a whole line.
pub struct Reply {
    data: Line,
    resp: u2,
    whole_line: bool,
    high: bool,
    id: u3,
    tc: u1,
}

pub struct WriteReply {
    resp: u2,
    tc: u1,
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

struct Reader {
    client: u4,
    tc: u1,
    id: u3,
    whole_line: bool,
    high: bool,
}

struct Writer {
    client: u4,
    tc: u1,
}

// Exact width = 1651 bits to match tc_array.v.in.
pub struct State {
    ar_valid: bool, ar_line: u34, reader: Reader, ar_client: u4,
    readers: Reader[64], oldest_read: u6, reads: u7,
    aw_valid: bool, w_valid: bool, aw_line: u34, wdata: Line, wstrb: u64, w_client: u4,
    writers: Writer[64], oldest_write: u6, writes: u7,
}

// Finds the first client that wants a turn, starting after the last one that had one.
fn next_client(wants: bool[16], last: u4) -> (bool, u4) {
    unroll_for! (k, (found, client)): (u32, (bool, u4)) in u32:0..u32:16 {
        let i = last + u4:1 + (k as u4);
        if !found && wants[i] { (true, i) } else { (found, client) }
    }((false, last))
}

fn is_high(addr: u40) -> bool { ((addr >> u32:5) as u1) as bool }

pub fn ddr4_arbiter(
    s: State, requests: Request[16], dc: DcIn,
) -> (State, Grant[16], Reply, WriteReply, DcOut) {
    // Reads
    let arvalid = s.ar_valid && s.reads != u7:64;
    let ar_sent = arvalid && dc.arready;
    let (reads, ar_client) = next_client(map(requests, |q: Request| -> bool { q.arvalid }), s.ar_client);
    let takes_read = reads && (!s.ar_valid || ar_sent);
    let ar = requests[ar_client];
    let reader = s.readers[s.oldest_read];
    let rready = requests[reader.client].rready;
    let read_done = dc.rvalid && rready;

    // Writes
    let aw_left = s.aw_valid && !dc.awready;
    let w_left = s.w_valid && !dc.wready;
    let (writes, w_client) = next_client(map(requests, |q: Request| -> bool { q.wvalid }), s.w_client);
    let takes_write = writes && !aw_left && !w_left && s.writes != u7:64;
    let w = requests[w_client];
    let w_high = is_high(w.awaddr);
    let writer = s.writers[s.oldest_write];

    let next = State {
        ar_valid: takes_read || (s.ar_valid && !ar_sent),
        ar_line: if takes_read { (ar.araddr >> u32:6) as u34 } else { s.ar_line },
        reader: if takes_read {
            Reader {
                client: ar_client, tc: ar.ar_tc, id: ar.arid, whole_line: ar.whole_line,
                high: is_high(ar.araddr)
            }
        } else { s.reader },
        ar_client: if takes_read { ar_client } else { s.ar_client },
        readers: if ar_sent {
            update(s.readers, s.oldest_read + (s.reads as u6), s.reader)
        } else { s.readers },
        oldest_read: s.oldest_read + (read_done as u6),
        reads: s.reads + (ar_sent as u7) - (read_done as u7),
        aw_valid: takes_write || aw_left,
        w_valid: takes_write || w_left,
        aw_line: if takes_write { (w.awaddr >> u32:6) as u34 } else { s.aw_line },
        wdata: if takes_write {
            if w_high { w.wdata ++ Half:0 } else { w.wdata as Line }
        } else { s.wdata },
        wstrb: if takes_write {
            if w_high { w.wstrb ++ u32:0 } else { w.wstrb as u64 }
        } else { s.wstrb },
        w_client: if takes_write { w_client } else { s.w_client },
        writers: if takes_write {
            update(s.writers, s.oldest_write + (s.writes as u6), Writer { client: w_client, tc: w.w_tc })
        } else { s.writers },
        oldest_write: s.oldest_write + (dc.bvalid as u6),
        writes: s.writes + (takes_write as u7) - (dc.bvalid as u7),
    };
    let grants = for (i, grants) in u32:0..u32:16 {
        update(grants, i, Grant {
            arready: takes_read && ar_client == i as u4,
            rvalid: dc.rvalid && reader.client == i as u4,
            wready: takes_write && w_client == i as u4,
            bvalid: dc.bvalid && writer.client == i as u4,
        })
    }(zero!<Grant[16]>());
    let reply = Reply {
        data: dc.rdata, resp: if dc.rlast { dc.rresp } else { u2:2 },
        whole_line: reader.whole_line, high: reader.high, id: reader.id,
        tc: reader.tc,
    };
    let dc_out = DcOut {
        arvalid, araddr: s.ar_line ++ u6:0, rready,
        awvalid: s.aw_valid, awaddr: s.aw_line ++ u6:0,
        wvalid: s.w_valid, wdata: s.wdata, wstrb: s.wstrb, bready: true,
    };
    (next, grants, reply, WriteReply { resp: dc.bresp, tc: writer.tc }, dc_out)
}

#[test]
fn test_state_matches_the_register() { assert_eq(bit_count<State>(), u32:1651); }
