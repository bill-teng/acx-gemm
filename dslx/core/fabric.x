// Two TCs share a DDR4 endpoint. Each TC has two dedicated GDDR6 readers.
import axi;
import ddr4_arbiter;

type MasterIn = axi::MasterIn;
type MasterOut = axi::MasterOut;
type Sharing = axi::Sharing;
type Request = ddr4_arbiter::Request;
type Grant = ddr4_arbiter::Grant;
type Reply = ddr4_arbiter::Reply;
type WriteReply = ddr4_arbiter::WriteReply;

// A NAP allows 16 reads in flight with one ID (UG089 v1.3, p. 43), and all of ours have ID 0.
const MOST_READS = u6:32;

// The reads of weights and their scales of one TC, up to MOST_READS in flight. The two readers take
// turns, so the low bit of a read's place in `ids` tells which one has it.
struct Weights {
    ids: u3[32], oldest: u5, reads: u6,
}

// A line from DDR4 for one TC or both.
struct Line {
    reply: Reply,
    tcs: bool[2],
}

// Exact width = 1262 bits to match tc_array.v.in.
pub struct State {
    weights: Weights[2],
    // With two banks, one line goes to its TCs while the next one arrives.
    lines: Line[2], oldest: u1, held: u2, second_half: bool,
    last_read: u1, last_write: u1,
}

fn is_weights(id: u3) -> bool { id as u1 as bool }

fn has_response(s: Weights, g0: MasterIn, g1: MasterIn) -> bool {
    s.reads != u6:0 && if s.oldest as u1 as bool { g1.rvalid } else { g0.rvalid }
}

// Gives the reads of a TC to its two readers in turn, and returns their beats in the same order.
fn read_weights(
    s: Weights, q: MasterOut, takes: bool, g0: MasterIn, g1: MasterIn,
) -> (Weights, MasterIn, MasterOut, MasterOut) {
    let newest = s.oldest + (s.reads as u5);
    let asks = newest as u1 as bool;
    let wants = q.arvalid && is_weights(q.arid) && s.reads != MOST_READS;
    let sent = wants && if asks { g1.arready } else { g0.arready };

    let answers = s.oldest as u1 as bool;
    let from = if answers { g1 } else { g0 };
    let done = takes && from.rlast;
    let next = Weights {
        ids: if sent { update(s.ids, newest, q.arid) } else { s.ids },
        oldest: s.oldest + (done as u5),
        reads: s.reads + (sent as u6) - (done as u6),
    };
    let reply = MasterIn {
        arready: sent, rvalid: takes, rdata: from.rdata, rresp: from.rresp, rlast: from.rlast,
        rid: s.ids[s.oldest], ..zero!<MasterIn>()
    };
    let to = MasterOut { araddr: q.araddr, arlen: q.arlen, ..zero!<MasterOut>() };
    (
        next, reply,
        MasterOut { arvalid: wants && !asks, rready: takes && !answers, ..to },
        MasterOut { arvalid: wants && asks, rready: takes && answers, ..to },
    )
}

// Lets the TC that did not go last go first.
fn choose(wants: bool[2], last: u1) -> u1 { if wants[!last] { !last } else { last } }

// Merges what DDR4 and the weight readers send to one TC.
fn answer(
    tc: u1, weights: MasterIn, has_beat: bool, beat: MasterIn, request: Request, grant: Grant,
    write_reply: WriteReply,
) -> MasterIn {
    let written = grant.wready && request.w_tc == tc;
    MasterIn {
        arready: weights.arready || grant.arready[tc],
        awready: written, wready: written,
        bvalid: grant.bvalid && write_reply.tc == tc, bresp: write_reply.resp,
        ..if has_beat { beat } else { weights }
    }
}

pub fn fabric(
    s: State, banks: u2, q0: MasterOut, q1: MasterOut, share0: Sharing, share1: Sharing, grant: Grant, reply: Reply, write_reply: WriteReply,
    g0: MasterIn, g1: MasterIn, g2: MasterIn, g3: MasterIn,
) -> (State, MasterIn, MasterIn, Request, MasterOut, MasterOut, MasterOut, MasterOut) {
    let q = [q0, q1];
    let shares = [share0, share1];
    let reads = [q0.arvalid && !is_weights(q0.arid), q1.arvalid && !is_weights(q1.arid)];
    let waits = [reads[0] && share0.sharers != u6:0, reads[1] && share1.sharers != u6:0];
    let alone = [reads[0] && !waits[0], reads[1] && !waits[1]];
    let writes = [q0.awvalid && q0.wvalid, q1.awvalid && q1.wvalid];
    // A shared read may have to wait for other TCs, so it goes last. TC 0 leads if both share one.
    let ar_tc = if alone[0] || alone[1] { choose(alone, s.last_read) } else { !waits[0] as u1 };
    let w_tc = choose(writes, s.last_write);
    let rready = s.held != banks;
    let request = Request {
        arvalid: reads[ar_tc], araddr: q[ar_tc].araddr as u40,
        whole_line: q[ar_tc].arlen != u8:0, arid: q[ar_tc].arid, ar_tc,
        sharers: shares[ar_tc].sharers, waits, absent: [share0.absent, share1.absent],
        rready,
        wvalid: writes[w_tc], awaddr: q[w_tc].awaddr as u40, wdata: q[w_tc].wdata,
        wstrb: q[w_tc].wstrb, w_tc,
    };

    // The TCs take every beat at once. A beat from DDR4 goes ahead of the weights.
    let Line { reply: line, tcs } = s.lines[s.oldest];
    let has_line = s.held != u2:0;
    let ends_line = !line.whole_line || s.second_half;
    let high = if line.whole_line { s.second_half } else { line.high };
    let beat = MasterIn {
        rvalid: true,
        rdata: if high { (line.data >> u32:256) as uN[256] } else { line.data as uN[256] },
        rresp: line.resp, rlast: ends_line, rid: line.id, ..zero!<MasterIn>()
    };
    let to_tc0 = has_line && tcs[0];
    let to_tc1 = has_line && tcs[1];
    let takes0 = !to_tc0 && has_response(s.weights[u1:0], g0, g1);
    let takes1 = !to_tc1 && has_response(s.weights[u1:1], g2, g3);
    let (weights0, p0, o0, o1) = read_weights(s.weights[u1:0], q0, takes0, g0, g1);
    let (weights1, p1, o2, o3) = read_weights(s.weights[u1:1], q1, takes1, g2, g3);

    let arrives = grant.rvalid[0] || grant.rvalid[1];
    let leaves = has_line && ends_line;
    let next = State {
        weights: [weights0, weights1],
        lines: if arrives {
            update(s.lines, s.oldest + (s.held as u1), Line { reply, tcs: grant.rvalid })
        } else { s.lines },
        oldest: s.oldest ^ (leaves && banks == u2:2) as u1,
        held: s.held + (arrives as u2) - (leaves as u2),
        second_half: has_line && !ends_line,
        last_read: if grant.arready[ar_tc] { ar_tc } else { s.last_read },
        last_write: if grant.wready { w_tc } else { s.last_write },
    };
    let p0 = answer(u1:0, p0, to_tc0, beat, request, grant, write_reply);
    let p1 = answer(u1:1, p1, to_tc1, beat, request, grant, write_reply);
    (next, p0, p1, request, o0, o1, o2, o3)
}

#[test]
fn test_state_matches_the_register() { assert_eq(bit_count<State>(), u32:1262); }

#[test]
fn test_readers_take_turns_and_have_16_reads_each() {
    let q = MasterOut { arvalid: true, arid: u3:1, arlen: u8:15, ..zero!<MasterOut>() };
    let ready = MasterIn { arready: true, ..zero!<MasterIn>() };
    let (s, asked) = for (_, (s, asked)) in u32:0..u32:40 {
        let (s, _, to0, to1) = read_weights(s, q, false, ready, ready);
        (s, [asked[0] + to0.arvalid as u32, asked[1] + to1.arvalid as u32])
    }((zero!<Weights>(), u32[2]:[0, 0]));
    assert_eq(asked, u32[2]:[16, 16]);
    // The last beat of the oldest read makes room for one more.
    let last = MasterIn { rvalid: true, rlast: true, ..ready };
    let (s, _, _, _) = read_weights(s, q, true, last, ready);
    let (_, reply, to0, to1) = read_weights(s, q, false, ready, ready);
    assert_eq((reply.arready, to0.arvalid, to1.arvalid), (true, true, false));
}
