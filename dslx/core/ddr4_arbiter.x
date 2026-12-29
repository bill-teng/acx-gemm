// DDR4 Direct Connect (UG096). The 16 clients below are internal fabric channels,
// each shared by two TCs. Only the 512-bit master reaches the DDR controller.
// Up to 64 reads and 64 writes are in flight. All use ID 0, so they finish in order.
// A read that several TCs share waits until all of them ask for it, and then goes to all of them.
type Half = uN[256];
type Line = uN[512];

// What a pair of TCs asks for. A read covers one line, or half of one.
pub struct Request {
    arvalid: bool, araddr: u40, whole_line: bool, arid: u3, ar_tc: u1, sharers: u6,
    waits: bool[2], absent: bool[2],  // TCs with a shared read, and TCs that make no more reads
    rready: bool,
    wvalid: bool, awaddr: u40, wdata: Half, wstrb: u32, w_tc: u1,
}

pub struct Grant {
    arready: bool[2],
    rvalid: bool[2],
    wready: bool,
    bvalid: bool,
}

// A line on its way to one or more TCs. `high` picks the half to deliver if it is not a whole line.
pub struct Reply {
    data: Line,
    resp: u2,
    whole_line: bool,
    high: bool,
    id: u3,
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
    tcs: u32,  // One bit for each TC that gets the line
    id: u3,
    whole_line: bool,
    high: bool,
}

struct Writer {
    client: u4,
    tc: u1,
}

// Exact width = 3406 bits to match tc_array.v.in.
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

// Finds the TCs that a client's read is for, or none if some of them have not asked for it yet.
// Only the first TC that is still running can lead a shared read, since it takes part in them all.
fn readers_of(requests: Request[16]) -> u32[16] {
    let (waits, absent) = for (i, (waits, absent)) in u32:0..u32:32 {
        let request = requests[i >> u32:1];
        (bit_slice_update(waits, i, request.waits[i as u1]),
         bit_slice_update(absent, i, request.absent[i as u1]))
    }((u32:0, u32:0));
    let leader = ctz(!absent) >> u32:1;
    for (i, tcs) in u32:0..u32:16 {
        let request = requests[i];
        let sharers = ((uN[33]:1 << request.sharers) - uN[33]:1) as u32;
        let all_ask = i == leader && (sharers & !(waits | absent)) == u32:0;
        update(tcs, i, if !request.arvalid {
            u32:0
        } else if request.sharers == u6:0 {
            u32:1 << ((i as u4) ++ request.ar_tc)
        } else if all_ask {
            sharers & waits
        } else {
            u32:0
        })
    }(zero!<u32[16]>())
}

fn pair_of(tcs: u32, client: u32) -> bool[2] {
    let pair = (tcs >> (client << u32:1)) as u2;
    [pair as u1, (pair >> u32:1) as u1]
}

fn is_high(addr: u40) -> bool { ((addr >> u32:5) as u1) as bool }

pub fn ddr4_arbiter(
    s: State, requests: Request[16], dc: DcIn,
) -> (State, Grant[16], Reply, WriteReply, DcOut) {
    // Reads
    let arvalid = s.ar_valid && s.reads != u7:64;
    let ar_sent = arvalid && dc.arready;
    let read_tcs = readers_of(requests);
    let (reads, ar_client) = next_client(map(read_tcs, |tcs: u32| -> bool { tcs != u32:0 }), s.ar_client);
    let takes_read = reads && (!s.ar_valid || ar_sent);
    let ar = requests[ar_client];
    let reader = s.readers[s.oldest_read];
    let rready = for (i, ready) in u32:0..u32:16 {
        ready && (requests[i].rready || pair_of(reader.tcs, i) == bool[2]:[false, false])
    }(true);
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
                tcs: read_tcs[ar_client], id: ar.arid, whole_line: ar.whole_line,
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
            arready: pair_of(if takes_read { read_tcs[ar_client] } else { u32:0 }, i),
            rvalid: pair_of(if read_done { reader.tcs } else { u32:0 }, i),
            wready: takes_write && w_client == i as u4,
            bvalid: dc.bvalid && writer.client == i as u4,
        })
    }(zero!<Grant[16]>());
    let reply = Reply {
        data: dc.rdata, resp: if dc.rlast { dc.rresp } else { u2:2 },
        whole_line: reader.whole_line, high: reader.high, id: reader.id,
    };
    let dc_out = DcOut {
        arvalid, araddr: s.ar_line ++ u6:0, rready,
        awvalid: s.aw_valid, awaddr: s.aw_line ++ u6:0,
        wvalid: s.w_valid, wdata: s.wdata, wstrb: s.wstrb, bready: true,
    };
    (next, grants, reply, WriteReply { resp: dc.bresp, tc: writer.tc }, dc_out)
}

#[test]
fn test_state_matches_the_register() { assert_eq(bit_count<State>(), u32:3406); }

#[test]
fn test_a_shared_read_waits_for_every_tc_that_still_runs() {
    let dc = DcIn { arready: true, ..zero!<DcIn>() };
    let private = Request { arvalid: true, araddr: u40:0x40, ..zero!<Request>() };
    let shared = Request { arvalid: true, araddr: u40:0x80, sharers: u6:4, ..zero!<Request>() };
    let both = Request { waits: [true, true], ..shared };
    let nobody = zero!<Request[16]>();
    let none = bool[2]:[false, false];

    // TC 3 still makes a read of its own, which goes first.
    let requests = update(nobody, u32:0, both);
    let requests = update(requests, u32:1, Request { waits: [true, false], ar_tc: u1:1, ..private });
    let (_, grants, _, _, _) = ddr4_arbiter(zero!<State>(), requests, dc);
    assert_eq((grants[0].arready, grants[1].arready), (none, bool[2]:[false, true]));

    // TC 0 has failed, so TC 1 leads.
    let first = Request { waits: [false, true], absent: [true, false], ar_tc: u1:1, ..shared };
    let requests = update(update(nobody, u32:0, first), u32:1, both);
    let (s, grants, _, _, _) = ddr4_arbiter(zero!<State>(), requests, dc);
    assert_eq((grants[0].arready, grants[1].arready), (bool[2]:[false, true], bool[2]:[true, true]));

    // The line waits until both pairs have room.
    let (s, _, _, _, bus) = ddr4_arbiter(s, nobody, dc);
    assert_eq((bus.arvalid, bus.araddr), (true, u40:0x80));
    let line = DcIn { rvalid: true, rlast: true, ..dc };
    let room = Request { rready: true, ..zero!<Request>() };
    let (s, grants, _, _, bus) = ddr4_arbiter(s, update(nobody, u32:0, room), line);
    assert_eq((grants[0].rvalid, bus.rready), (none, false));
    let (_, grants, _, _, bus) = ddr4_arbiter(s, update(update(nobody, u32:0, room), u32:1, room), line);
    assert_eq((grants[0].rvalid, grants[1].rvalid), (bool[2]:[false, true], bool[2]:[true, true]));
    assert_eq(bus.rready, true);
}
