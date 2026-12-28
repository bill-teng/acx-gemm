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
const RETIRE = u4:3;
const WRITE = u4:4;
const RESPONSE = u4:5;
const DONE = u4:6;
const ERROR = u4:7;
const DRAIN = u4:8;
const FETCH = u4:9;
const LOAD = u4:10;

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
    common0: Beat, common1: Beat,
    common_scale: Beat, first_scale: Beat, second_scale: Beat,
    sum0: u24, sum1: u24,
    phase: u4, stream: u3,
    pending: bool, pending_second: bool, beat1: bool, two_beats: bool,
    write_second: bool, split: bool, submitted: bool,
    aw_done: bool, w_done: bool,
    queue_base: u64, count: u32,
    pad: uN[1207],
}

fn blocks(c: Job) -> u32 { ((c.k - u32:1) >> u32:5) + u32:1 }
fn stride(c: Job) -> u64 { (blocks(c) as u64) << u32:5 }
fn scale_stride(c: Job) -> u64 { ((blocks(c) as u64) + u64:31) & !u64:31 }
fn inner_count(c: Job) -> u32 { if c.decode { c.n } else { c.m } }
fn outer_count(c: Job) -> u32 { if c.decode { c.m } else { c.n } }
fn row_bytes(c: Job) -> u64 { (c.n as u64) * u64:3 }
fn c_step(c: Job) -> u64 { if c.decode { u64:3 } else { row_bytes(c) } }
fn c_outer_step(c: Job) -> u64 { if c.decode { row_bytes(c) } else { u64:3 } }

// Engines take turns by row, or by column if there are too few rows to go around.
// One of the two loops steps through this engine's turns, and the other through every index.
fn by_rows(c: Job, slot: Slot) -> bool { c.m >= slot.engines || c.m >= c.n }
fn loop_slot(slot: Slot, shared: bool) -> Slot {
    if shared { slot } else { Slot { index: u32:0, engines: u32:1 } }
}
fn inner_slot(c: Job, slot: Slot) -> Slot { loop_slot(slot, by_rows(c, slot) != c.decode) }
fn outer_slot(c: Job, slot: Slot) -> Slot { loop_slot(slot, by_rows(c, slot) == c.decode) }
fn has_second(s: State, slot: Slot) -> bool {
    inner_count(s.cfg) - s.inner > inner_slot(s.cfg, slot).engines
}
fn second_offset(s: State, slot: Slot) -> u64 {
    (inner_slot(s.cfg, slot).engines as u64) * stride(s.cfg)
}
fn c_offset(s: State, slot: Slot) -> u64 {
    if s.write_second {
        s.c_addr + (inner_slot(s.cfg, slot).engines as u64) * c_step(s.cfg)
    } else {
        s.c_addr
    }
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

// Points the inner loop at this engine's first row or column.
fn begin_inner(s: State, slot: Slot) -> State {
    let first = inner_slot(s.cfg, slot).index;
    let (unique, unique_scale) =
        if s.cfg.decode { (s.cfg.b_base, s.cfg.sb_base) } else { (s.cfg.a_base, s.cfg.sa_base) };
    State {
        phase: REQUEST, stream: COMMON_SCALE, inner: first, block: u32:0,
        unique_addr: unique + (first as u64) * stride(s.cfg),
        unique_scale_addr: unique_scale + (first as u64) * scale_stride(s.cfg),
        c_addr: s.c_origin + (first as u64) * c_step(s.cfg),
        sum0: u24:0, sum1: u24:0,
        write_second: false, split: false, aw_done: false, w_done: false,
        ..s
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
    let base_bits = c.a_base | c.b_base | c.sa_base | c.sb_base | c.c_base;
    let dc_bases = c.a_base | c.sa_base | c.sb_base | c.c_base;
    let dc_ok = !TC || ((dc_bases >> u32:40) == u64:0);
    let valid = (kernel == GEMM) && (decode <= u32:1) && (reserved == u32:0) &&
                (c.m != u32:0) && (c.n != u32:0) && (c.k != u32:0) &&
                ((base_bits as u5) == u5:0) && dc_ok;
    let first = outer_slot(c, slot).index;
    let (common, common_scale) =
        if c.decode { (c.a_base, c.sa_base) } else { (c.b_base, c.sb_base) };
    let job = State {
        cfg: c, outer: first,
        common_addr: common + (first as u64) * stride(c),
        common_scale_addr: common_scale + (first as u64) * scale_stride(c),
        c_origin: c.c_base + (first as u64) * c_outer_step(c),
        queue_base: s.queue_base, count: s.count,
        ..zero!<State>()
    };
    if !valid {
        State { phase: ERROR, ..job }
    } else if first < outer_count(c) && inner_slot(c, slot).index < inner_count(c) {
        begin_inner(job, slot)
    } else {
        finish_job<TC>(job)
    }
}

fn scale_byte(word: Beat, index: u5) -> u8 {
    (word >> ((index as u32) << u32:3)) as u8
}

fn read_addr(s: State, slot: Slot) -> u64 {
    let scale_off = ((s.block >> u32:5) as u64) << u32:5;
    let data_off = (s.block as u64) << u32:5;
    match s.stream {
        COMMON_SCALE => s.common_scale_addr + scale_off,
        FIRST_SCALE => s.unique_scale_addr + scale_off,
        SECOND_SCALE => {
            let step = inner_slot(s.cfg, slot).engines as u64;
            s.unique_scale_addr + step * scale_stride(s.cfg) + scale_off
        },
        COMMON => s.common_addr + data_off,
        FIRST => s.unique_addr + data_off,
        _ => s.unique_addr + second_offset(s, slot) + data_off,
    }
}

fn read_is_two_beats(s: State, slot: Slot) -> bool {
    let data_off = (s.block as u64) << u32:5;
    let common_ok = ((s.common_addr + data_off) & u64:4095) <= u64:4032;
    let first_ok = ((s.unique_addr + data_off) & u64:4095) <= u64:4032;
    let second_addr = s.unique_addr + second_offset(s, slot) + data_off;
    let second_ok = !has_second(s, slot) || ((second_addr & u64:4095) <= u64:4032);
    (s.stream == COMMON || s.stream == FIRST || s.stream == SECOND) &&
    (s.block + u32:1 < blocks(s.cfg)) &&
    ((s.block & u32:31) != u32:31) &&
    common_ok && first_ok && second_ok
}

fn read_is_weight(s: State) -> bool {
    if s.cfg.decode { s.stream == FIRST || s.stream == SECOND }
    else { s.stream == COMMON }
}

fn write_beat(s: State, slot: Slot) -> (u64, Beat, u32, bool) {
    let offset = c_offset(s, slot);
    let first_byte = (offset & u64:31) as u32;
    let value = if s.write_second { s.sum1 } else { s.sum0 };
    if !s.split {
        let shift = first_byte << u32:3;
        let data = (value as Beat) << shift;
        let strb = match first_byte {
            u32:30 => u32:0x3 << u32:30,
            u32:31 => u32:0x1 << u32:31,
            _ => u32:0x7 << first_byte,
        };
        (offset & !u64:31, data, strb, first_byte >= u32:30)
    } else if first_byte == u32:30 {
        ((offset & !u64:31) + u64:32, (value >> u24:16) as Beat, u32:0x1, false)
    } else {
        ((offset & !u64:31) + u64:32, (value >> u24:8) as Beat, u32:0x3, false)
    }
}

fn load_mac(s: State, common: Beat, unique: Beat, second: bool) -> State {
    let sb = (s.block & u32:31) as u5;
    let cs = scale_byte(s.common_scale, sb);
    let us = scale_byte(if second { s.second_scale } else { s.first_scale }, sb);
    State {
        a: if s.cfg.decode { common } else { unique },
        b: if s.cfg.decode { unique } else { common },
        sa: if s.cfg.decode { cs } else { us },
        sb: if s.cfg.decode { us } else { cs },
        acc: if second { s.sum1 } else { s.sum0 },
        pending: true, pending_second: second, submitted: false,
        ..s
    }
}

fn retire_mac(s: State, result: u24) -> State {
    State {
        sum0: if s.pending_second { s.sum0 } else { result },
        sum1: if s.pending_second { result } else { s.sum1 },
        pending: false, submitted: false,
        ..s
    }
}

fn after_beat(s: State, slot: Slot) -> State {
    let next_block = s.block + u32:1;
    let more_blocks = next_block < blocks(s.cfg);
    if !s.beat1 && s.two_beats {
        State { block: next_block, beat1: true, ..s }
    } else {
        let base_block = if s.two_beats { s.block - u32:1 } else { s.block };
        let pair_done_block = s.block + u32:1;
        match s.stream {
            FIRST => {
                if has_second(s, slot) {
                    State { phase: REQUEST, stream: SECOND, block: base_block, beat1: false, ..s }
                } else if more_blocks {
                    let need_scale = (pair_done_block & u32:31) == u32:0;
                    State {
                        phase: REQUEST,
                        stream: if need_scale { COMMON_SCALE } else { COMMON },
                        block: pair_done_block, beat1: false, ..s
                    }
                } else {
                    State { phase: RETIRE, beat1: false, ..s }
                }
            },
            _ => {
                if more_blocks {
                    let need_scale = (pair_done_block & u32:31) == u32:0;
                    State {
                        phase: REQUEST,
                        stream: if need_scale { COMMON_SCALE } else { COMMON },
                        block: pair_done_block, beat1: false, ..s
                    }
                } else {
                    State { phase: RETIRE, beat1: false, ..s }
                }
            },
        }
    }
}

fn after_write<TC: bool>(s: State, slot: Slot) -> State {
    let (_, _, _, needs_split) = write_beat(s, slot);
    if needs_split {
        State { phase: WRITE, split: true, aw_done: false, w_done: false, ..s }
    } else if !s.write_second && has_second(s, slot) {
        State { phase: WRITE, write_second: true, split: false, aw_done: false, w_done: false, ..s }
    } else {
        let engines = inner_slot(s.cfg, slot).engines;
        let step_in = if has_second(s, slot) { engines << u32:1 } else { engines };
        if inner_count(s.cfg) - s.inner > step_in {
            State {
                phase: REQUEST,
                stream: if blocks(s.cfg) > u32:32 { COMMON_SCALE } else { FIRST_SCALE },
                inner: s.inner + step_in, block: u32:0,
                unique_addr: s.unique_addr + (step_in as u64) * stride(s.cfg),
                unique_scale_addr: s.unique_scale_addr + (step_in as u64) * scale_stride(s.cfg),
                c_addr: s.c_addr + (step_in as u64) * c_step(s.cfg),
                sum0: u24:0, sum1: u24:0,
                write_second: false, split: false, aw_done: false, w_done: false,
                ..s
            }
        } else {
            let step_out = outer_slot(s.cfg, slot).engines;
            if outer_count(s.cfg) - s.outer > step_out {
                begin_inner(State {
                    outer: s.outer + step_out,
                    common_addr: s.common_addr + (step_out as u64) * stride(s.cfg),
                    common_scale_addr:
                        s.common_scale_addr + (step_out as u64) * scale_stride(s.cfg),
                    c_origin: s.c_origin + (step_out as u64) * c_outer_step(s.cfg),
                    ..s
                }, slot)
            } else {
                finish_job<TC>(s)
            }
        }
    }
}

// Holds the result of a queue until all_done, when every engine that shares it has finished.
fn step<CLOCKED: bool, TC: bool>(
    s: State, cmd: Command, slot: Slot, all_done: bool, bus: MasterIn, result: u24,
    result_valid: bool,
) -> (State, Status, MasterOut, bool, bool) {
    let mac_done = s.pending && (!CLOCKED || result_valid);
    let st0 = if mac_done { retire_mac(s, result) } else { s };
    let launch = CLOCKED && st0.pending && !st0.submitted;
    let st1 = if launch { State { submitted: true, ..st0 } } else { st0 };

    let (w_addr, w_data, w_strb, _) = write_beat(st1, slot);
    let need_mac_free = st1.phase == RECEIVE && (st1.stream == FIRST || st1.stream == SECOND);
    let rready = (st1.phase == RECEIVE && (!need_mac_free || !st1.pending)) ||
                 st1.phase == DRAIN || st1.phase == LOAD;
    let fetching = st1.phase == FETCH;
    let arvalid = st1.phase == REQUEST || fetching;
    let awvalid = st1.phase == WRITE && !st1.aw_done;
    let wvalid = st1.phase == WRITE && !st1.w_done;
    let bready = st1.phase == RESPONSE;

    // A read can fail while the MAC is busy. Its late result must not reach the next command.
    let failed = st1.phase == ERROR && !st1.pending;

    let status = Status {
        ready: st1.phase == IDLE,
        done: st1.phase == DONE || failed,
        error: failed,
    };
    let bus_out = MasterOut {
        arvalid,
        araddr: if fetching { st1.queue_base } else if arvalid { read_addr(st1, slot) } else { u64:0 },
        arlen: if fetching || (arvalid && read_is_two_beats(st1, slot)) { u8:1 } else { u8:0 },
        rready,
        awvalid,
        awaddr: if awvalid { w_addr } else { u64:0 },
        wvalid,
        wdata: if wvalid { w_data } else { Beat:0 },
        wstrb: if wvalid { w_strb } else { u32:0 },
        bready,
    };

    let next = match st1.phase {
        IDLE => if cmd.start { fetch<TC>(cmd.queue_base, cmd.count) } else { st1 },
        FETCH => if bus.arready { State { phase: LOAD, ..st1 } } else { st1 },
        LOAD => {
            if !bus.rvalid {
                st1
            } else if bus.rresp != u2:0 || bus.rlast != st1.beat1 {
                State { phase: if bus.rlast { ERROR } else { DRAIN }, ..st1 }
            } else if !st1.beat1 {
                State { common0: bus.rdata, beat1: true, ..st1 }
            } else {
                begin_job<TC>(st1, st1.common0, bus.rdata, slot)
            }
        },
        REQUEST => if bus.arready {
            State { phase: RECEIVE, two_beats: read_is_two_beats(st1, slot), beat1: false, ..st1 }
        } else { st1 },
        RECEIVE => {
            if !rready || !bus.rvalid {
                st1
            } else {
                let expect_last = !st1.two_beats || st1.beat1;
                if bus.rresp != u2:0 || bus.rlast != expect_last {
                    State { phase: if bus.rlast { ERROR } else { DRAIN }, ..st1 }
                } else {
                    match st1.stream {
                        COMMON_SCALE => State {
                            phase: REQUEST, stream: FIRST_SCALE, common_scale: bus.rdata, ..st1
                        },
                        FIRST_SCALE => State {
                            phase: REQUEST,
                            stream: if has_second(st1, slot) { SECOND_SCALE } else { COMMON },
                            first_scale: bus.rdata, ..st1
                        },
                        SECOND_SCALE => State {
                            phase: REQUEST, stream: COMMON, second_scale: bus.rdata, ..st1
                        },
                        COMMON => {
                            let st2 = if !st1.beat1 {
                                State { common0: bus.rdata, ..st1 }
                            } else {
                                State { common1: bus.rdata, ..st1 }
                            };
                            if !st1.beat1 && st1.two_beats {
                                State { beat1: true, ..st2 }
                            } else {
                                State { phase: REQUEST, stream: FIRST, beat1: false, ..st2 }
                            }
                        },
                        FIRST => {
                            let common = if st1.beat1 { st1.common1 } else { st1.common0 };
                            after_beat(load_mac(st1, common, bus.rdata, false), slot)
                        },
                        _ => {
                            let common = if st1.beat1 { st1.common1 } else { st1.common0 };
                            after_beat(load_mac(st1, common, bus.rdata, true), slot)
                        },
                    }
                }
            }
        },
        RETIRE => if !st1.pending { State { phase: WRITE, aw_done: false, w_done: false, ..st1 } } else { st1 },
        WRITE => {
            let aw_ok = st1.aw_done || bus.awready;
            let w_ok = st1.w_done || bus.wready;
            if aw_ok && w_ok {
                State { phase: RESPONSE, aw_done: false, w_done: false, ..st1 }
            } else {
                State { aw_done: aw_ok, w_done: w_ok, ..st1 }
            }
        },
        RESPONSE => if !bus.bvalid { st1 }
                    else if bus.bresp != u2:0 { State { phase: ERROR, ..st1 } }
                    else { after_write<TC>(st1, slot) },
        DRAIN => if bus.rvalid && bus.rlast { State { phase: ERROR, ..st1 } } else { st1 },
        _ => if !cmd.start && !st1.pending && all_done { zero!<State>() } else { st1 },
    };

    (next, status, bus_out, launch, st1.phase == REQUEST && read_is_weight(st1))
}

pub fn engine(
    state: State, cmd: Command, slot: Slot, all_done: bool, bus: MasterIn, result: u24,
) -> (State, Status, MasterOut) {
    let (ns, status, bus_out, _, _) = step<false, false>(state, cmd, slot, all_done, bus, result, true);
    (ns, status, bus_out)
}

pub fn scheduled(
    state: State, cmd: Command, slot: Slot, all_done: bool, bus: MasterIn, result: u24,
    result_valid: bool,
) -> (State, Status, MasterOut, bool) {
    let (ns, status, bus_out, launch, _) =
        step<true, false>(state, cmd, slot, all_done, bus, result, result_valid);
    (ns, status, bus_out, launch)
}

pub fn tc_engine(
    state: State, cmd: Command, slot: Slot, all_done: bool, bus: MasterIn, result: u24,
    result_valid: bool,
) -> (State, Status, MasterOut, bool, bool) {
    step<true, true>(state, cmd, slot, all_done, bus, result, result_valid)
}

const ALONE = Slot { index: u32:0, engines: u32:1 };

#[test]
fn test_error_waits_for_pending_mac() {
    let busy = State { phase: ERROR, pending: true, submitted: true, ..zero!<State>() };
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
    let cmd = Command { start: true, queue_base: u64:64, count: u32:2 };
    let (s, _, _, _, _) = tc_step(zero!<State>(), cmd, zero!<MasterIn>());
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
        phase: RESPONSE, cfg: job, queue_base: u64:64, count: u32:2, ..zero!<State>()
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

fn start(queue_base: u64, count: u32) -> u4 {
    let cmd = Command { start: true, queue_base, count };
    let (s, _, _, _, _) = tc_step(zero!<State>(), cmd, zero!<MasterIn>());
    s.phase
}

#[test]
fn test_rejects_bad_queues() {
    assert_eq(start(u64:64, u32:0), ERROR);
    assert_eq(start(u64:32, u32:1), ERROR);
    assert_eq(start(u64:1 << u32:40, u32:1), ERROR);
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
    let s = State { phase: LOAD, count: u32:1, ..zero!<State>() };
    let s = begin_job<true>(s, (u32:1 as uN[128]) ++ shape, Beat:0, slot);
    let (_, words, sum) = for (_, (s, words, sum)) in u32:0..u32:64 {
        if s.phase == DONE {
            (s, words, sum)
        } else {
            let (_, _, _, crosses) = write_beat(s, slot);
            let (words, sum) =
                if crosses { (words, sum) } else { (words + u32:1, sum + c_offset(s, slot)) };
            (after_write<true>(s, slot), words, sum)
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
fn test_engine_without_a_share_skips_the_job() {
    let slot = Slot { index: u32:40, engines: u32:41 };
    let s = State { phase: LOAD, queue_base: u64:64, count: u32:2, ..zero!<State>() };
    let s = begin_job<true>(s, LOW, HIGH, slot);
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
