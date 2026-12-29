// Two TCs share a DDR4 endpoint. Their weights do not come this way.
import axi;
import ddr4_arbiter;

type MasterIn = axi::MasterIn;
type MasterOut = axi::MasterOut;
type Sharing = axi::Sharing;
type Request = ddr4_arbiter::Request;
type Grant = ddr4_arbiter::Grant;
type Reply = ddr4_arbiter::Reply;
type WriteReply = ddr4_arbiter::WriteReply;

// A line from DDR4 for one TC or both.
struct Line {
    reply: Reply,
    tcs: bool[2],
}

// Exact width = 1048 bits to match tc_array.v.in.
pub struct State {
    // With two banks, one line goes to its TCs while the next one arrives.
    lines: Line[2], oldest: u1, held: u2, second_half: bool,
    last_read: u1, last_write: u1,
}

// Lets the TC that did not go last go first.
fn choose(wants: bool[2], last: u1) -> u1 { if wants[!last] { !last } else { last } }

// What DDR4 sends to one TC.
fn answer(
    tc: u1, has_beat: bool, beat: MasterIn, request: Request, grant: Grant,
    write_reply: WriteReply,
) -> MasterIn {
    let written = grant.wready && request.w_tc == tc;
    MasterIn {
        arready: grant.arready[tc],
        awready: written, wready: written,
        bvalid: grant.bvalid && write_reply.tc == tc, bresp: write_reply.resp,
        ..if has_beat { beat } else { zero!<MasterIn>() }
    }
}

pub fn fabric(
    s: State, banks: u2, q0: MasterOut, q1: MasterOut, share0: Sharing, share1: Sharing, grant: Grant, reply: Reply, write_reply: WriteReply,
) -> (State, MasterIn, MasterIn, Request) {
    let q = [q0, q1];
    let shares = [share0, share1];
    let reads = [q0.arvalid, q1.arvalid];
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

    // The TCs take every beat at once.
    let Line { reply: line, tcs } = s.lines[s.oldest];
    let has_line = s.held != u2:0;
    let ends_line = !line.whole_line || s.second_half;
    let high = if line.whole_line { s.second_half } else { line.high };
    let beat = MasterIn {
        rvalid: true,
        rdata: if high { (line.data >> u32:256) as uN[256] } else { line.data as uN[256] },
        rresp: line.resp, rlast: ends_line, rid: line.id, ..zero!<MasterIn>()
    };
    let arrives = grant.rvalid[0] || grant.rvalid[1];
    let leaves = has_line && ends_line;
    let next = State {
        lines: if arrives {
            update(s.lines, s.oldest + (s.held as u1), Line { reply, tcs: grant.rvalid })
        } else { s.lines },
        oldest: s.oldest ^ (leaves && banks == u2:2) as u1,
        held: s.held + (arrives as u2) - (leaves as u2),
        second_half: has_line && !ends_line,
        last_read: if grant.arready[ar_tc] { ar_tc } else { s.last_read },
        last_write: if grant.wready { w_tc } else { s.last_write },
    };
    let p0 = answer(u1:0, has_line && tcs[0], beat, request, grant, write_reply);
    let p1 = answer(u1:1, has_line && tcs[1], beat, request, grant, write_reply);
    (next, p0, p1, request)
}

#[test]
fn test_state_matches_the_register() { assert_eq(bit_count<State>(), u32:1048); }
