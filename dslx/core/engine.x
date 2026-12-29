import axi;

type MasterIn = axi::MasterIn;
type MasterOut = axi::MasterOut;
type Beat = uN[256];

// Runs `count` descriptors, which lie next to each other from the address `queue_base`.
pub struct Command {
    start: bool,
    queue_base: u64,
    count: u32,
}

// This engine's place among those that share a queue. Tied to build-time constants.
pub struct Slot {
    index: u32,
    engines: u32,
}

const ALONE = Slot { index: u32:0, engines: u32:1 };

// The operands of one descriptor. host/gemm.hpp defines the format in memory.
pub struct Job {
    decode: bool,
    m: u32, n: u32, k: u32,
    a_base: u64, b_base: u64, sa_base: u64, sb_base: u64, c_base: u64,
}

pub struct Status {
    ready: bool,
    done: bool,
    error: bool,
}

const IDLE = u4:0;
const REQUEST = u4:1;
const RECEIVE = u4:2;
const WRITE = u4:3;
const DONE = u4:4;
const ERROR = u4:5;
const DRAIN = u4:6;
const FETCH = u4:7;
const LOAD = u4:8;

const GEMM = u32:1;
const DESCRIPTOR_BYTES = u64:64;

const COMMON_SCALE = u3:0;
const FIRST_SCALE = u3:1;
const SECOND_SCALE = u3:2;
const COMMON = u3:3;
const FIRST = u3:4;
const SECOND = u3:5;

// First 5 fields (552 bits) are sliced directly by gemm.v to drive mac.
// Padded to 4096 bits to match gemm.v.in's state register.
pub struct State {
    a: Beat, b: Beat, sa: u8, sb: u8, acc: u24,
    cfg: Job,
    outer: u32, inner: u32, block: u32,
    common_addr: u64, unique_addr: u64, common_scale_addr: u64, unique_scale_addr: u64,
    c_origin: u64, c_addr: u64,
    common: Beat[2],
    // Indexed by COMMON_SCALE, FIRST_SCALE and SECOND_SCALE.
    scales: Beat[3],
    sums: u24[2],
    phase: u4, stream: u3,
    pending: bool, pending_second: bool, two_beats: bool,
    last: bool,  // The next beat ends its burst
    split: bool,
    launch: bool,  // The MAC takes its operands in this cycle
    aw_done: bool, w_done: bool,  // Once both are set, the write waits for its response
    queue_base: u64, count: u32,
    pad: uN[1208],
}

fn blocks(c: Job) -> u32 { ((c.k - u32:1) >> u32:5) + u32:1 }
fn stride(c: Job) -> u64 { (blocks(c) as u64) << u32:5 }
fn scale_stride(c: Job) -> u64 { ((blocks(c) as u64) + u64:31) & !u64:31 }

// These describe the loop over rows or the one over columns. Decode has rows in the outer loop and
// columns in the inner one, and prefill the opposite.
fn count(c: Job, rows: bool) -> u32 { if rows { c.m } else { c.n } }
fn c_step(c: Job, rows: bool) -> u64 { if rows { (c.n as u64) * u64:3 } else { u64:3 } }
// The operand that the loop steps through, and its scales.
fn bases(c: Job, rows: bool) -> (u64, u64) {
    if rows { (c.a_base, c.sa_base) } else { (c.b_base, c.sb_base) }
}

// Engines take turns by row, or by column if there are too few rows to go around.
// One of the two loops steps through this engine's turns, and the other through every index.
fn loop_slot(c: Job, slot: Slot, rows: bool) -> Slot {
    let by_rows = c.m >= slot.engines || c.m >= c.n;
    if by_rows == rows { slot } else { ALONE }
}
fn inner_slot(c: Job, slot: Slot) -> Slot { loop_slot(c, slot, !c.decode) }
// Whether this engine has another row or column after `inner`. Reads and the MAC take a pair at a
// time, and writes take one.
fn has_second(s: State, slot: Slot) -> bool {
    count(s.cfg, !s.cfg.decode) - s.inner > inner_slot(s.cfg, slot).engines
}

// Starts reading the first descriptor of a queue. TC engines keep queues in DDR4.
fn fetch<TC: bool>(queue_base: u64, count: u32) -> State {
    let dc_ok = !TC || ((queue_base >> u32:40) == u64:0);
    let valid = (count != u32:0) && ((queue_base as u6) == u6:0) && dc_ok;
    State { phase: if valid { FETCH } else { ERROR }, queue_base, count, ..zero!<State>() }
}

// Moves on to the next descriptor, if there is one.
fn finish_job<TC: bool>(s: State) -> State {
    if s.count > u32:1 {
        fetch<TC>(s.queue_base + DESCRIPTOR_BYTES, s.count - u32:1)
    } else {
        State { phase: DONE, ..s }
    }
}

// Moves the inner loop on by `step` rows or columns, and starts a new pair there.
fn advance_inner(s: State, step: u32, stream: u3) -> State {
    State {
        phase: REQUEST, stream, inner: s.inner + step, block: u32:0,
        unique_addr: s.unique_addr + (step as u64) * stride(s.cfg),
        unique_scale_addr: s.unique_scale_addr + (step as u64) * scale_stride(s.cfg),
        c_addr: s.c_addr + (step as u64) * c_step(s.cfg, !s.cfg.decode),
        // The sum of the second row or column of a pair is next in line.
        sums: [s.sums[u1:1], u24:0], split: false,
        ..s
    }
}

// Moves the outer loop on by `step`, and points the inner loop at this engine's first row or
// column. Finishes the job if either loop has no turn left for this engine.
fn advance_outer<TC: bool>(s: State, step: u32, slot: Slot) -> State {
    let first = inner_slot(s.cfg, slot).index;
    if count(s.cfg, s.cfg.decode) - s.outer > step && first < count(s.cfg, !s.cfg.decode) {
        let (unique_addr, unique_scale_addr) = bases(s.cfg, !s.cfg.decode);
        let c_origin = s.c_origin + (step as u64) * c_step(s.cfg, s.cfg.decode);
        advance_inner(State {
            outer: s.outer + step,
            common_addr: s.common_addr + (step as u64) * stride(s.cfg),
            common_scale_addr: s.common_scale_addr + (step as u64) * scale_stride(s.cfg),
            c_origin, inner: u32:0, unique_addr, unique_scale_addr, c_addr: c_origin,
            ..s
        }, first, COMMON_SCALE)
    } else {
        finish_job<TC>(s)
    }
}

fn begin_job<TC: bool>(s: State, low: Beat, high: Beat, slot: Slot) -> State {
    let kernel = low as u32;
    let decode = (low >> u32:32) as u32;
    let reserved = (low >> u32:160) as u32;
    let c = Job {
        decode: decode as bool,
        m: (low >> u32:64) as u32,
        n: (low >> u32:96) as u32,
        k: (low >> u32:128) as u32,
        a_base: (low >> u32:192) as u64,
        b_base: high as u64,
        sa_base: (high >> u32:64) as u64,
        sb_base: (high >> u32:128) as u64,
        c_base: (high >> u32:192) as u64,
    };
    let dc_bases = c.a_base | c.sa_base | c.sb_base | c.c_base;
    let base_bits = dc_bases | c.b_base;
    let dc_ok = !TC || ((dc_bases >> u32:40) == u64:0);
    let valid = (kernel == GEMM) && (decode <= u32:1) && (reserved == u32:0) &&
                (c.m != u32:0) && (c.n != u32:0) && (c.k != u32:0) &&
                ((base_bits as u5) == u5:0) && dc_ok;
    let first = loop_slot(c, slot, c.decode).index;
    let (common_addr, common_scale_addr) = bases(c, c.decode);
    let job = State {
        cfg: c, common_addr, common_scale_addr, c_origin: c.c_base,
        queue_base: s.queue_base, count: s.count,
        ..zero!<State>()
    };
    if !valid {
        State { phase: ERROR, ..job }
    } else {
        advance_outer<TC>(job, first, slot)
    }
}

fn read_request(s: State, slot: Slot) -> (u64, bool) {
    let scale_off = ((s.block >> u32:5) as u64) << u32:5;
    let data_off = (s.block as u64) << u32:5;
    let step = inner_slot(s.cfg, slot).engines as u64;
    let common = s.common_addr + data_off;
    let first = s.unique_addr + data_off;
    let second = s.unique_addr + step * stride(s.cfg) + data_off;
    let addr = match s.stream {
        COMMON_SCALE => s.common_scale_addr + scale_off,
        FIRST_SCALE => s.unique_scale_addr + scale_off,
        SECOND_SCALE => s.unique_scale_addr + step * scale_stride(s.cfg) + scale_off,
        COMMON => common,
        FIRST => first,
        _ => second,
    };
    let common_ok = (common & u64:4095) <= u64:4032;
    let first_ok = (first & u64:4095) <= u64:4032;
    let second_ok = !has_second(s, slot) || (second & u64:4095) <= u64:4032;
    let two_beats = (s.stream >= COMMON) &&
                    (s.block + u32:1 < blocks(s.cfg)) &&
                    ((s.block & u32:31) != u32:31) &&
                    common_ok && first_ok && second_ok;
    (addr, two_beats)
}

fn write_beat(s: State) -> (u64, Beat, u32, bool) {
    let line = s.c_addr & !u64:31;
    let first_byte = s.c_addr as u5;
    let value = s.sums[u1:0];
    // The word can run over into the next line, which the second write of a split covers.
    let data = (value as uN[512]) << (first_byte ++ u3:0);
    let strb = u64:7 << first_byte;
    if s.split {
        (line + u64:32, (data >> u32:256) as Beat, (strb >> u32:32) as u32, false)
    } else {
        (line, data as Beat, strb as u32, first_byte >= u5:30)
    }
}

fn load_mac(s: State, unique: Beat) -> State {
    let second = s.stream == SECOND;
    let common = s.common[s.last];
    let index = (s.block as u5) ++ u3:0;
    let cs = s.scales[COMMON_SCALE][index+:u8];
    // FIRST and SECOND come as far after COMMON as their scales come after COMMON_SCALE.
    let us = s.scales[s.stream - COMMON][index+:u8];
    let (a, b, sa, sb) =
        if s.cfg.decode { (common, unique, cs, us) } else { (unique, common, us, cs) };
    State {
        a, b, sa, sb, acc: s.sums[second],
        pending: true, pending_second: second, launch: true, ..s
    }
}

fn after_beat(s: State, slot: Slot) -> State {
    let next_block = s.block + u32:1;
    let more_blocks = next_block < blocks(s.cfg);
    if !s.last {
        State { block: next_block, last: true, ..s }
    } else if s.stream == FIRST && has_second(s, slot) {
        State { phase: REQUEST, stream: SECOND, block: s.block - (s.two_beats as u32), ..s }
    } else if more_blocks {
        let need_scale = (next_block & u32:31) == u32:0;
        State {
            phase: REQUEST, stream: if need_scale { COMMON_SCALE } else { COMMON },
            block: next_block, ..s
        }
    } else {
        State { phase: WRITE, ..s }
    }
}

fn after_write<TC: bool>(s: State, slot: Slot) -> State {
    let (_, _, _, needs_split) = write_beat(s);
    let step_out = loop_slot(s.cfg, slot, s.cfg.decode).engines;
    let next = advance_inner(s, inner_slot(s.cfg, slot).engines,
                             if blocks(s.cfg) > u32:32 { COMMON_SCALE } else { FIRST_SCALE });
    if needs_split {
        State { split: true, ..s }
    } else if s.stream == SECOND {
        // The pair's first word is done. This also changes the stream, so the second word ends it.
        State { phase: WRITE, ..next }
    } else if has_second(s, slot) {
        next
    } else {
        advance_outer<TC>(s, step_out, slot)
    }
}

// Holds the result of a queue until all_done, when every engine that shares it has finished.
fn step<TC: bool>(
    s: State, cmd: Command, slot: Slot, all_done: bool, bus: MasterIn, result: u24,
    result_valid: bool,
) -> (State, Status, MasterOut, bool, bool) {
    let st1 = if s.pending && result_valid {
        let sums = update(s.sums, s.pending_second, result);
        State { sums, pending: false, launch: false, ..s }
    } else {
        State { launch: false, ..s }
    };

    let (w_addr, w_data, w_strb, _) = write_beat(st1);
    let need_mac_free = st1.stream >= FIRST;
    let rready = (st1.phase == RECEIVE && (!need_mac_free || !st1.pending)) ||
                 st1.phase == DRAIN || st1.phase == LOAD;
    // The first write starts in the cycle after the last sum arrives.
    let writing = st1.phase == WRITE && !s.pending;
    let awvalid = writing && !st1.aw_done;
    let wvalid = writing && !st1.w_done;
    let bready = writing && st1.aw_done && st1.w_done;

    // A read can fail while the MAC is busy. Its late result must not reach the next command.
    let failed = st1.phase == ERROR && !st1.pending;

    let status = Status {
        ready: st1.phase == IDLE,
        done: st1.phase == DONE || failed,
        error: failed,
    };
    let (addr, two_beats) = read_request(st1, slot);
    let (arvalid, araddr, arlen) = match st1.phase {
        FETCH => (true, st1.queue_base, u8:1),
        REQUEST => (true, addr, two_beats as u8),
        _ => (false, u64:0, u8:0),
    };
    let awaddr = if awvalid { w_addr } else { u64:0 };
    let (wdata, wstrb) = if wvalid { (w_data, w_strb) } else { (Beat:0, u32:0) };
    let bus_out = MasterOut {
        arvalid, araddr, arlen, rready, awvalid, awaddr, wvalid, wdata, wstrb, bready,
    };

    let waiting = match st1.phase {
        IDLE => !cmd.start,
        FETCH | REQUEST => !bus.arready,
        LOAD | RECEIVE | DRAIN => !rready || !bus.rvalid,
        WRITE => s.pending || (bready && !bus.bvalid),
        _ => cmd.start || st1.pending || !all_done,
    };
    let bad_beat = bus.rresp != u2:0 || bus.rlast != st1.last;
    let common = update(st1.common, st1.last, bus.rdata);
    let next = if waiting {
        st1
    } else if st1.phase == DRAIN || (rready && bad_beat) {
        State { phase: if bus.rlast { ERROR } else { DRAIN }, ..st1 }
    } else if rready && !st1.last && st1.stream <= COMMON {
        // A descriptor loads with stream 0.
        State { common, last: true, ..st1 }
    } else {
        match st1.phase {
            IDLE => fetch<TC>(cmd.queue_base, cmd.count),
            FETCH => State { phase: LOAD, ..st1 },
            LOAD => begin_job<TC>(st1, st1.common[u1:0], bus.rdata, slot),
            REQUEST => State { phase: RECEIVE, two_beats, last: !two_beats, ..st1 },
            RECEIVE => match st1.stream {
                COMMON => State { phase: REQUEST, stream: FIRST, common, ..st1 },
                FIRST | SECOND => after_beat(load_mac(st1, bus.rdata), slot),
                scale => State {
                    phase: REQUEST,
                    stream: if scale == FIRST_SCALE && !has_second(st1, slot) {
                        COMMON
                    } else {
                        scale + u3:1
                    },
                    scales: update(st1.scales, scale, bus.rdata), ..st1
                },
            },
            WRITE => if !bready {
                State {
                    aw_done: st1.aw_done || bus.awready, w_done: st1.w_done || bus.wready, ..st1
                }
            } else if bus.bresp != u2:0 {
                State { phase: ERROR, ..st1 }
            } else {
                after_write<TC>(State { aw_done: false, w_done: false, ..st1 }, slot)
            },
            _ => zero!<State>(),
        }
    };

    let weight = st1.phase == REQUEST && st1.stream >= COMMON &&
                 (st1.stream == COMMON) != st1.cfg.decode;
    (next, status, bus_out, s.launch, weight)
}

pub fn engine(
    state: State, cmd: Command, slot: Slot, all_done: bool, bus: MasterIn, result: u24,
) -> (State, Status, MasterOut) {
    let (ns, status, bus_out, _, _) = step<false>(state, cmd, slot, all_done, bus, result, true);
    (ns, status, bus_out)
}

pub fn scheduled(
    state: State, cmd: Command, slot: Slot, all_done: bool, bus: MasterIn, result: u24,
    result_valid: bool,
) -> (State, Status, MasterOut, bool) {
    let (ns, status, bus_out, launch, _) =
        step<false>(state, cmd, slot, all_done, bus, result, result_valid);
    (ns, status, bus_out, launch)
}

pub fn tc_engine(
    state: State, cmd: Command, slot: Slot, all_done: bool, bus: MasterIn, result: u24,
    result_valid: bool,
) -> (State, Status, MasterOut, bool, bool) {
    step<true>(state, cmd, slot, all_done, bus, result, result_valid)
}

#[test]
fn test_error_waits_for_pending_mac() {
    let busy = State { phase: ERROR, pending: true, ..zero!<State>() };
    let (waiting, status, _, _) = scheduled(busy, zero!<Command>(), ALONE, true, zero!<MasterIn>(), u24:0, false);
    assert_eq((waiting.phase, waiting.pending), (ERROR, true));
    assert_eq((status.ready, status.done, status.error), (false, false, false));

    let (idle, status, _, _) = scheduled(waiting, zero!<Command>(), ALONE, true, zero!<MasterIn>(), u24:0x3f8000, true);
    assert_eq(idle, zero!<State>());
    assert_eq((status.ready, status.done, status.error), (false, true, true));
}

// Each field of this descriptor has a different value.
const LOW = u32:0x22 ++ u32:0x2220 ++ u32:0 ++ u32:97 ++ u32:11 ++ u32:3 ++ u32:1 ++ GEMM;
const HIGH = u64:0x60 ++ u64:0x80 ++ u64:0xa0 ++ u64:0xc0;

fn tc_step(s: State, cmd: Command, bus: MasterIn) -> (State, Status, MasterOut, bool, bool) {
    tc_engine(s, cmd, ALONE, true, bus, u24:0, false)
}

fn start(queue_base: u64, count: u32) -> State {
    let cmd = Command { start: true, queue_base, count };
    let (s, _, _, _, _) = tc_step(zero!<State>(), cmd, zero!<MasterIn>());
    s
}

fn load(low: Beat, high: Beat) -> State {
    let first = MasterIn { rvalid: true, rdata: low, ..zero!<MasterIn>() };
    let last = MasterIn { rvalid: true, rdata: high, rlast: true, ..zero!<MasterIn>() };
    let s = State { phase: LOAD, queue_base: u64:64, count: u32:2, ..zero!<State>() };
    let (s, _, _, _, _) = tc_step(s, zero!<Command>(), first);
    let (s, _, _, _, _) = tc_step(s, zero!<Command>(), last);
    s
}

#[test]
fn test_fetches_descriptor_from_ddr() {
    let s = start(u64:64, u32:2);
    let ready = MasterIn { arready: true, ..zero!<MasterIn>() };
    let (s, _, bus, _, weight) = tc_step(s, zero!<Command>(), ready);
    assert_eq((bus.arvalid, bus.araddr, bus.arlen), (true, u64:64, u8:1));
    assert_eq(weight, false);
    assert_eq(s.phase, LOAD);

    let s = load(LOW, HIGH);
    assert_eq((s.phase, s.queue_base, s.count), (REQUEST, u64:64, u32:2));
    assert_eq(s.cfg, Job {
        decode: true, m: u32:3, n: u32:11, k: u32:97, a_base: u64:0x2200002220,
        b_base: u64:0xc0, sa_base: u64:0xa0, sb_base: u64:0x80, c_base: u64:0x60,
    });
}

#[test]
fn test_queue_advances_until_the_last_job() {
    let job = Job { m: u32:1, n: u32:1, k: u32:1, ..zero!<Job>() };
    let last_write = State {
        phase: WRITE, aw_done: true, w_done: true, cfg: job, queue_base: u64:64, count: u32:2,
        ..zero!<State>()
    };
    let ok = MasterIn { bvalid: true, ..zero!<MasterIn>() };
    let (s, _, _, _, _) = tc_step(last_write, zero!<Command>(), ok);
    assert_eq(s, State { phase: FETCH, queue_base: u64:128, count: u32:1, ..zero!<State>() });
    let (s, _, _, _, _) = tc_step(State { count: u32:1, ..last_write }, zero!<Command>(), ok);
    assert_eq(s.phase, DONE);

    let failed = MasterIn { bresp: u2:2, ..ok };
    let (s, _, _, _, _) = tc_step(last_write, zero!<Command>(), failed);
    let (s, status, _, _, _) = tc_step(s, zero!<Command>(), zero!<MasterIn>());
    assert_eq((status.done, status.error), (true, true));
    assert_eq(s, zero!<State>());
}

#[test]
fn test_rejects_bad_queues() {
    assert_eq(start(u64:64, u32:0).phase, ERROR);
    assert_eq(start(u64:32, u32:1).phase, ERROR);
    assert_eq(start(u64:1 << u32:40, u32:1).phase, ERROR);
    // Only TC engines limit the address.
    let cmd = Command { start: true, queue_base: u64:1 << u32:40, count: u32:1 };
    let (s, _, _, _) = scheduled(zero!<State>(), cmd, ALONE, true, zero!<MasterIn>(), u24:0, false);
    assert_eq(s.phase, FETCH);
}

#[test]
fn test_rejects_bad_descriptors() {
    assert_eq(load(LOW ^ Beat:1, HIGH).phase, ERROR);  // Kernel
    assert_eq(load(LOW | (Beat:2 << u32:32), HIGH).phase, ERROR);  // Decode
    assert_eq(load(LOW & !(Beat:0xffffffff << u32:64), HIGH).phase, ERROR);  // M
    assert_eq(load(LOW & !(Beat:0xffffffff << u32:96), HIGH).phase, ERROR);  // N
    assert_eq(load(LOW & !(Beat:0xffffffff << u32:128), HIGH).phase, ERROR);  // K
    assert_eq(load(LOW | (Beat:1 << u32:160), HIGH).phase, ERROR);  // Reserved
    assert_eq(load(LOW | (Beat:1 << u32:192), HIGH).phase, ERROR);  // Unaligned A
    assert_eq(load(LOW | (Beat:1 << u32:232), HIGH).phase, ERROR);  // A beyond DDR4
    assert_eq(load(LOW, HIGH | (Beat:1 << u32:104)).phase, ERROR);  // A scales beyond DDR4
    assert_eq(load(LOW, HIGH | (Beat:1 << u32:168)).phase, ERROR);  // B scales beyond DDR4
    assert_eq(load(LOW, HIGH | (Beat:1 << u32:232)).phase, ERROR);  // C beyond DDR4
    assert_eq(load(LOW, HIGH | (Beat:1 << u32:40)).phase, REQUEST);  // B is not in DDR4
}

#[test]
fn test_fetch_error_drains_the_burst() {
    let s = State { phase: LOAD, queue_base: u64:64, count: u32:1, ..zero!<State>() };
    let bad = MasterIn { rvalid: true, rresp: u2:2, ..zero!<MasterIn>() };
    let (s, _, _, _, _) = tc_step(s, zero!<Command>(), bad);
    assert_eq(s.phase, DRAIN);
    let (s, _, _, _, _) = tc_step(s, zero!<Command>(), MasterIn { rlast: true, ..bad });
    assert_eq(s.phase, ERROR);
}

// Counts the C words that one engine writes, and adds up their offsets into C.
fn share(m: u32, n: u32, decode: bool, slot: Slot) -> (u32, u64) {
    let shape = n ++ m ++ (decode as u32) ++ GEMM;
    let s = begin_job<true>(start(u64:0, u32:1), (u32:1 as uN[128]) ++ shape, Beat:0, slot);
    let (_, words, sum) = for (_, (s, words, sum)) in u32:0..u32:64 {
        if s.phase == DONE {
            (s, words, sum)
        } else if s.split {
            (after_write<true>(s, slot), words, sum)
        } else {
            (after_write<true>(s, slot), words + u32:1, sum + s.c_addr)
        }
    }((s, u32:0, u64:0));
    (words, sum)
}

fn check_shares<ENGINES: u32>(m: u32, n: u32, decode: bool, most: u32) {
    let (words, sum) = for (index, (words, sum)) in u32:0..ENGINES {
        let (w, o) = share(m, n, decode, Slot { index, engines: ENGINES });
        assert_lt(w, most + u32:1);
        (words + w, sum + o)
    }((u32:0, u64:0));
    let all = (m * n) as u64;
    assert_eq((words, sum), (m * n, u64:3 * all * (all - u64:1) / u64:2));
}

#[test]
fn test_engines_share_a_job() {
    for (decode, ()) in [false, true] {
        check_shares<u32:1>(u32:3, u32:7, decode, u32:21);
        check_shares<u32:3>(u32:4, u32:5, decode, u32:10);  // By row, two rows at most
        check_shares<u32:4>(u32:3, u32:9, decode, u32:9);  // By column, three at most
        check_shares<u32:5>(u32:4, u32:2, decode, u32:2);  // By row, since it has more rows
        check_shares<u32:32>(u32:1, u32:40, decode, u32:2);
    }(())
}

#[test]
fn test_writes_both_words_of_a_pair() {
    let job = Job { m: u32:3, n: u32:1, k: u32:1, ..zero!<Job>() };
    let first = State {
        phase: WRITE, stream: SECOND, cfg: job, sums: [u24:1, u24:2], ..zero!<State>()
    };
    let second = after_write<true>(first, ALONE);
    assert_eq((second.phase, second.c_addr, second.sums[u1:0]), (WRITE, u64:3, u24:2));
    assert_eq(after_write<true>(second, ALONE).phase, REQUEST);
}

#[test]
fn test_splits_a_word_that_crosses_a_line() {
    let job = Job { m: u32:1, n: u32:1, k: u32:1, ..zero!<Job>() };
    let s = State { phase: WRITE, cfg: job, c_addr: u64:30, ..zero!<State>() };
    let s = after_write<true>(s, ALONE);
    assert_eq((s.phase, s.split), (WRITE, true));
    assert_eq(after_write<true>(s, ALONE).phase, DONE);
}

#[test]
fn test_engine_without_a_share_skips_the_job() {
    let slot = Slot { index: u32:40, engines: u32:41 };
    let s = begin_job<true>(start(u64:64, u32:2), LOW, HIGH, slot);
    assert_eq(s, State { phase: FETCH, queue_base: u64:128, count: u32:1, ..zero!<State>() });
    assert_eq(begin_job<true>(s, LOW, HIGH, slot).phase, DONE);
}

#[test]
fn test_result_waits_for_every_engine() {
    for (phase, ()) in [DONE, ERROR] {
        let ended = State { phase, ..zero!<State>() };
        let pins = zero!<Command>();
        let (s, status, _, _) =
            scheduled(ended, pins, ALONE, false, zero!<MasterIn>(), u24:0, false);
        assert_eq((s, status.ready, status.done, status.error), (ended, false, true, phase == ERROR));
        let (s, _, _, _) = scheduled(ended, pins, ALONE, true, zero!<MasterIn>(), u24:0, false);
        assert_eq(s, zero!<State>());
    }(())
}
