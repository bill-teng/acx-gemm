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

struct Sent {
    pair: bool,
    id: u3,
}

// The reads of weights and their scales of one TC. A pair of beats comes from both readers at once.
struct Weights {
    ar0_done: bool, ar1_done: bool,
    sent: Sent[64], oldest: u6, reads: u7,
    second_beat: bool,
}

// A line from DDR4 for one TC or both.
struct Line {
    reply: Reply,
    tcs: bool[2],
}

// Exact width = 1592 bits to match tc_array.v.in.
pub struct State {
    weights: Weights[2],
    // With two banks, one line goes to its TCs while the next one arrives.
    lines: Line[2], oldest: u1, held: u2, second_half: bool,
    last_read: u1, last_write: u1,
}

fn is_weights(id: u3) -> bool { id as u1 as bool }

fn has_response(s: Weights, g0: MasterIn, g1: MasterIn) -> bool {
    s.reads != u7:0 && if s.second_beat { g1.rvalid } else { g0.rvalid }
}

// Splits these reads of a TC between its two readers, and merges their responses in order.
fn read_weights(
    s: Weights, q: MasterOut, takes: bool, g0: MasterIn, g1: MasterIn,
) -> (Weights, MasterIn, MasterOut, MasterOut) {
    let pair = q.arlen != u8:0;
    let wants = q.arvalid && is_weights(q.arid) && s.reads != u7:64;
    let ar0 = wants && !s.ar0_done;
    let ar1 = wants && pair && !s.ar1_done;
    let ar0_done = s.ar0_done || g0.arready;
    let ar1_done = !pair || s.ar1_done || g1.arready;
    let sent = wants && ar0_done && ar1_done;

    let current = s.sent[s.oldest];
    let ends_read = s.second_beat || !current.pair;
    let done = takes && ends_read;
    let next = Weights {
        ar0_done: wants && !sent && ar0_done,
        ar1_done: wants && !sent && pair && ar1_done,
        sent: if sent {
            update(s.sent, s.oldest + (s.reads as u6), Sent { pair, id: q.arid })
        } else { s.sent },
        oldest: s.oldest + (done as u6),
        reads: s.reads + (sent as u7) - (done as u7),
        second_beat: if takes { !ends_read } else { s.second_beat },
    };
    let from = if s.second_beat { g1 } else { g0 };
    let reply = MasterIn {
        arready: sent, rvalid: takes, rdata: from.rdata,
        rresp: if from.rlast { from.rresp } else { u2:2 },
        rlast: ends_read, rid: current.id, ..zero!<MasterIn>()
    };
    let to0 = MasterOut {
        arvalid: ar0, araddr: q.araddr, rready: takes && !s.second_beat, ..zero!<MasterOut>()
    };
    let to1 = MasterOut {
        arvalid: ar1, araddr: q.araddr + u64:32, rready: takes && s.second_beat,
        ..zero!<MasterOut>()
    };
    (next, reply, to0, to1)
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
fn test_state_matches_the_register() { assert_eq(bit_count<State>(), u32:1592); }
