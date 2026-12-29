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
    bvalid: bool[2],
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

// Exact widths to match CMakeLists.txt: 3406 bits with a WRITER of 5 bits, and 5134 with one of 32.
pub struct State<WRITER: u32> {
    ar_valid: bool, ar_line: u34, reader: Reader, ar_client: u4,
    readers: Reader[64], oldest_read: u6, reads: u7,
    aw_valid: bool, w_valid: bool, aw_line: u34, wdata: Line, wstrb: u64, w_client: u4,
    writers: uN[WRITER][64], oldest_write: u6, writes: u7,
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

fn line_of(addr: u40) -> u34 { (addr >> u32:6) as u34 }

// Moves a write to its half of the line.
fn line_write(request: Request) -> (Line, u64) {
    if is_high(request.awaddr) {
        (request.wdata ++ Half:0, request.wstrb ++ u32:0)
    } else {
        (request.wdata as Line, request.wstrb as u64)
    }
}

// Puts the writes of the clients in `takes` into one line.
fn merge(requests: Request[16], takes: bool[16]) -> (u32, Line, u64) {
    for (i, (tcs, data, strb)): (u32, (u32, Line, u64)) in u32:0..u32:16 {
        let request = requests[i];
        if !takes[i] {
            (tcs, data, strb)
        } else {
            let (line, enable) = line_write(request);
            (tcs | (u32:1 << ((i as u4) ++ request.w_tc)), data | line, strb | enable)
        }
    }((u32:0, Line:0, u64:0))
}

// The arbiters differ only in the two functions below and in the width of WRITER.

// Gives the clients whose writes go to DDR4 with the write of `client`, what to keep to answer their
// TCs, and the line. Without merging, the write goes alone and five bits name its TC. With merging,
// the other writes to the same line go along, and each TC has a bit. The arbiter never waits for more
// of them to come.
fn writes_with<MERGE: bool, WRITER: u32>(
    requests: Request[16], client: u4,
) -> (bool[16], uN[WRITER], Line, u64) {
    let first = requests[client];
    const if MERGE {
        let takes = for (i, takes): (u32, bool[16]) in u32:0..u32:16 {
            let request = requests[i];
            update(takes, i, request.wvalid && line_of(request.awaddr) == line_of(first.awaddr))
        }(zero!<bool[16]>());
        let (tcs, data, strb) = merge(requests, takes);
        (takes, tcs as uN[WRITER], data, strb)
    } else {
        let (data, strb) = line_write(first);
        (update(zero!<bool[16]>(), client, true), (client ++ first.w_tc) as uN[WRITER], data, strb)
    }
}

// Finds the TCs that a write response is for.
fn answered<MERGE: bool, WRITER: u32>(writer: uN[WRITER]) -> u32 {
    const if MERGE { writer as u32 } else { u32:1 << writer }
}

fn step<MERGE: bool, WRITER: u32 = {if MERGE { u32:32 } else { u32:5 }}>(
    s: State<WRITER>, requests: Request[16], dc: DcIn,
) -> (State<WRITER>, Grant[16], Reply, WriteReply, DcOut) {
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
    let (takes, writer, wdata, wstrb) = writes_with<MERGE, WRITER>(requests, w_client);
    let answers = answered<MERGE, WRITER>(s.writers[s.oldest_write]);

    let next = State<WRITER> {
        ar_valid: takes_read || (s.ar_valid && !ar_sent),
        ar_line: if takes_read { line_of(ar.araddr) } else { s.ar_line },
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
        aw_line: if takes_write { line_of(w.awaddr) } else { s.aw_line },
        wdata: if takes_write { wdata } else { s.wdata },
        wstrb: if takes_write { wstrb } else { s.wstrb },
        w_client: if takes_write { w_client } else { s.w_client },
        writers: if takes_write {
            update(s.writers, s.oldest_write + (s.writes as u6), writer)
        } else { s.writers },
        oldest_write: s.oldest_write + (dc.bvalid as u6),
        writes: s.writes + (takes_write as u7) - (dc.bvalid as u7),
    };
    let grants = for (i, grants) in u32:0..u32:16 {
        update(grants, i, Grant {
            arready: pair_of(if takes_read { read_tcs[ar_client] } else { u32:0 }, i),
            rvalid: pair_of(if read_done { reader.tcs } else { u32:0 }, i),
            wready: takes_write && takes[i],
            bvalid: pair_of(if dc.bvalid { answers } else { u32:0 }, i),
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
    (next, grants, reply, WriteReply { resp: dc.bresp }, dc_out)
}

pub fn ddr4_arbiter(
    s: State<u32:5>, requests: Request[16], dc: DcIn,
) -> (State<u32:5>, Grant[16], Reply, WriteReply, DcOut) {
    step<false>(s, requests, dc)
}

pub fn merging_ddr4_arbiter(
    s: State<u32:32>, requests: Request[16], dc: DcIn,
) -> (State<u32:32>, Grant[16], Reply, WriteReply, DcOut) {
    step<true>(s, requests, dc)
}

#[test]
fn test_state_matches_the_register() {
    assert_eq((bit_count<State<u32:5>>(), bit_count<State<u32:32>>()), (u32:3406, u32:5134));
}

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
    let (_, grants, _, _, _) = ddr4_arbiter(zero!<State<u32:5>>(), requests, dc);
    assert_eq((grants[0].arready, grants[1].arready), (none, bool[2]:[false, true]));

    // TC 0 has failed, so TC 1 leads.
    let first = Request { waits: [false, true], absent: [true, false], ar_tc: u1:1, ..shared };
    let requests = update(update(nobody, u32:0, first), u32:1, both);
    let (s, grants, _, _, _) = ddr4_arbiter(zero!<State<u32:5>>(), requests, dc);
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

#[test]
fn test_writes_to_a_line_go_together() {
    let dc = DcIn { awready: true, wready: true, ..zero!<DcIn>() };
    let low = Request {
        wvalid: true, awaddr: u40:0x40, wdata: Half:0x11, wstrb: u32:1,
        ..zero!<Request>()
    };
    let high = Request { awaddr: u40:0x60, wdata: Half:0x22, wstrb: u32:2, w_tc: u1:1, ..low };
    let other = Request { awaddr: u40:0x80, ..low };
    let nobody = zero!<Request[16]>();
    let requests = update(update(update(nobody, u32:2, low), u32:5, other), u32:9, high);
    let (s, grants, _, _, _) = merging_ddr4_arbiter(zero!<State<u32:32>>(), requests, dc);
    assert_eq((grants[2].wready, grants[5].wready, grants[9].wready), (true, false, true));

    let done = DcIn { bvalid: true, ..dc };
    let (_, grants, _, _, bus) = merging_ddr4_arbiter(s, nobody, done);
    assert_eq((bus.awaddr, bus.wdata, bus.wstrb), (u40:0x40, Half:0x22 ++ Half:0x11, u32:2 ++ u32:1));
    let none = bool[2]:[false, false];
    assert_eq((grants[2].bvalid, grants[5].bvalid, grants[9].bvalid),
              (bool[2]:[true, false], none, bool[2]:[false, true]));
}

#[test]
fn test_writes_go_one_at_a_time_without_merging() {
    let dc = DcIn { awready: true, wready: true, ..zero!<DcIn>() };
    let low = Request {
        wvalid: true, awaddr: u40:0x40, wdata: Half:0x11, wstrb: u32:1,
        ..zero!<Request>()
    };
    let high = Request { awaddr: u40:0x60, wdata: Half:0x22, wstrb: u32:2, w_tc: u1:1, ..low };
    let nobody = zero!<Request[16]>();
    let requests = update(update(nobody, u32:2, low), u32:9, high);
    let (s, grants, _, _, _) = ddr4_arbiter(zero!<State<u32:5>>(), requests, dc);
    assert_eq((grants[2].wready, grants[9].wready), (true, false));

    let (s, grants, _, _, bus) = ddr4_arbiter(s, update(nobody, u32:9, high), dc);
    assert_eq(grants[9].wready, true);
    assert_eq((bus.wdata, bus.wstrb), (Half:0x11 as Line, u32:1 as u64));

    let done = DcIn { bvalid: true, ..dc };
    let (s, grants, _, _, bus) = ddr4_arbiter(s, nobody, done);
    assert_eq((bus.wdata, bus.wstrb), (Half:0x22 ++ Half:0, u32:2 ++ u32:0));
    let none = bool[2]:[false, false];
    assert_eq((grants[2].bvalid, grants[9].bvalid), (bool[2]:[true, false], none));
    let (_, grants, _, _, _) = ddr4_arbiter(s, nobody, done);
    assert_eq((grants[2].bvalid, grants[9].bvalid), (none, bool[2]:[false, true]));
}
