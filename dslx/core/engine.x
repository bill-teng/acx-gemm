type Beat = uN[256];

pub struct Command {
    start: bool,
    decode: bool,
    m: u32, n: u32, k: u32,
    a_base: u64, b_base: u64, sa_base: u64, sb_base: u64, c_base: u64,
}

pub struct BusIn {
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

pub struct BusOut {
    ready: bool,
    done: bool,
    error: bool,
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

const IDLE = u4:0;
const REQUEST = u4:1;
const RECEIVE = u4:2;
const RETIRE = u4:3;
const WRITE = u4:4;
const RESPONSE = u4:5;
const DONE = u4:6;
const ERROR = u4:7;
const DRAIN = u4:8;

const COMMON_SCALE = u3:0;
const FIRST_SCALE = u3:1;
const SECOND_SCALE = u3:2;
const COMMON = u3:3;
const FIRST = u3:4;
const SECOND = u3:5;

// First 5 fields (552 bits) are sliced directly by gemm.v to drive lane.
// Padded to 4096 bits to match gemm.v.in's state register.
pub struct State {
    a: Beat, b: Beat, sa: u8, sb: u8, acc: u24,
    cfg: Command,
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
    pad: uN[1302],
}

fn blocks(c: Command) -> u32 { ((c.k - u32:1) >> u32:5) + u32:1 }
fn stride(c: Command) -> u64 { (blocks(c) as u64) << u32:5 }
fn scale_stride(c: Command) -> u64 { ((blocks(c) as u64) + u64:31) & !u64:31 }
fn inner_count(c: Command) -> u32 { if c.decode { c.n } else { c.m } }
fn outer_count(c: Command) -> u32 { if c.decode { c.m } else { c.n } }
fn has_second(s: State) -> bool { s.inner + u32:1 < inner_count(s.cfg) }
fn row_bytes(c: Command) -> u64 { (c.n as u64) * u64:3 }
fn c_step(c: Command) -> u64 { if c.decode { u64:3 } else { row_bytes(c) } }
fn c_offset(s: State) -> u64 {
    if s.write_second { s.c_addr + c_step(s.cfg) } else { s.c_addr }
}

fn begin_command<TC: bool>(c: Command) -> State {
    let base_bits = c.a_base | c.b_base | c.sa_base | c.sb_base | c.c_base;
    let dc_bases = c.a_base | c.sa_base | c.sb_base | c.c_base;
    let dc_ok = !TC || ((dc_bases >> u32:40) == u64:0);
    let valid = (c.m != u32:0) && (c.n != u32:0) && (c.k != u32:0) &&
                ((base_bits as u5) == u5:0) && dc_ok;
    State {
        phase: if valid { REQUEST } else { ERROR },
        cfg: c,
        common_addr: if c.decode { c.a_base } else { c.b_base },
        unique_addr: if c.decode { c.b_base } else { c.a_base },
        common_scale_addr: if c.decode { c.sa_base } else { c.sb_base },
        unique_scale_addr: if c.decode { c.sb_base } else { c.sa_base },
        c_origin: c.c_base, c_addr: c.c_base,
        ..zero!<State>()
    }
}

fn scale_byte(word: Beat, index: u5) -> u8 {
    (word >> ((index as u32) << u32:3)) as u8
}

fn read_addr(s: State) -> u64 {
    let scale_off = ((s.block >> u32:5) as u64) << u32:5;
    let data_off = (s.block as u64) << u32:5;
    match s.stream {
        COMMON_SCALE => s.common_scale_addr + scale_off,
        FIRST_SCALE => s.unique_scale_addr + scale_off,
        SECOND_SCALE => s.unique_scale_addr + scale_stride(s.cfg) + scale_off,
        COMMON => s.common_addr + data_off,
        FIRST => s.unique_addr + data_off,
        _ => s.unique_addr + stride(s.cfg) + data_off,
    }
}

fn read_is_two_beats(s: State) -> bool {
    let data_off = (s.block as u64) << u32:5;
    let common_ok = ((s.common_addr + data_off) & u64:4095) <= u64:4032;
    let first_ok = ((s.unique_addr + data_off) & u64:4095) <= u64:4032;
    let second_ok = !has_second(s) || (((s.unique_addr + stride(s.cfg) + data_off) & u64:4095) <= u64:4032);
    (s.stream == COMMON || s.stream == FIRST || s.stream == SECOND) &&
    (s.block + u32:1 < blocks(s.cfg)) &&
    ((s.block & u32:31) != u32:31) &&
    common_ok && first_ok && second_ok
}

fn read_is_weight(s: State) -> bool {
    if s.cfg.decode { s.stream == FIRST || s.stream == SECOND }
    else { s.stream == COMMON }
}

fn write_lane(s: State) -> (u64, Beat, u32, bool) {
    let offset = c_offset(s);
    let lane = (offset & u64:31) as u32;
    let value = if s.write_second { s.sum1 } else { s.sum0 };
    if !s.split {
        let shift = lane << u32:3;
        let data = (value as Beat) << shift;
        let strb = match lane {
            u32:30 => u32:0x3 << u32:30,
            u32:31 => u32:0x1 << u32:31,
            _ => u32:0x7 << lane,
        };
        (offset & !u64:31, data, strb, lane >= u32:30)
    } else if lane == u32:30 {
        ((offset & !u64:31) + u64:32, (value >> u24:16) as Beat, u32:0x1, false)
    } else {
        ((offset & !u64:31) + u64:32, (value >> u24:8) as Beat, u32:0x3, false)
    }
}

fn load_lane(s: State, common: Beat, unique: Beat, second: bool) -> State {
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

fn retire_lane(s: State, result: u24) -> State {
    State {
        sum0: if s.pending_second { s.sum0 } else { result },
        sum1: if s.pending_second { result } else { s.sum1 },
        pending: false, submitted: false,
        ..s
    }
}

fn after_beat(s: State) -> State {
    let next_block = s.block + u32:1;
    let more_blocks = next_block < blocks(s.cfg);
    if !s.beat1 && s.two_beats {
        State { block: next_block, beat1: true, ..s }
    } else {
        let base_block = if s.two_beats { s.block - u32:1 } else { s.block };
        let pair_done_block = s.block + u32:1;
        match s.stream {
            FIRST => {
                if has_second(s) {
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

fn after_write(s: State) -> State {
    let (_, _, _, needs_split) = write_lane(s);
    if needs_split {
        State { phase: WRITE, split: true, aw_done: false, w_done: false, ..s }
    } else if !s.write_second && has_second(s) {
        State { phase: WRITE, write_second: true, split: false, aw_done: false, w_done: false, ..s }
    } else {
        let step_in = if has_second(s) { u32:2 } else { u32:1 };
        let next_inner = s.inner + step_in;
        if next_inner < inner_count(s.cfg) {
            State {
                phase: REQUEST,
                stream: if blocks(s.cfg) > u32:32 { COMMON_SCALE } else { FIRST_SCALE },
                inner: next_inner, block: u32:0,
                unique_addr: s.unique_addr + (step_in as u64) * stride(s.cfg),
                unique_scale_addr: s.unique_scale_addr + (step_in as u64) * scale_stride(s.cfg),
                c_addr: s.c_addr + (step_in as u64) * c_step(s.cfg),
                sum0: u24:0, sum1: u24:0,
                write_second: false, split: false, aw_done: false, w_done: false,
                ..s
            }
        } else {
            let next_outer = s.outer + u32:1;
            if next_outer < outer_count(s.cfg) {
                let next_c = s.c_origin + (if s.cfg.decode { row_bytes(s.cfg) } else { u64:3 });
                State {
                    phase: REQUEST, stream: COMMON_SCALE,
                    outer: next_outer, inner: u32:0, block: u32:0,
                    common_addr: s.common_addr + stride(s.cfg),
                    unique_addr: if s.cfg.decode { s.cfg.b_base } else { s.cfg.a_base },
                    common_scale_addr: s.common_scale_addr + scale_stride(s.cfg),
                    unique_scale_addr: if s.cfg.decode { s.cfg.sb_base } else { s.cfg.sa_base },
                    c_origin: next_c, c_addr: next_c,
                    sum0: u24:0, sum1: u24:0,
                    write_second: false, split: false, aw_done: false, w_done: false,
                    ..s
                }
            } else {
                State { phase: DONE, write_second: false, split: false, aw_done: false, w_done: false, ..s }
            }
        }
    }
}

fn step<CLOCKED: bool, TC: bool>(
    s: State, cmd: Command, bus: BusIn, result: u24, result_valid: bool,
) -> (State, BusOut, bool, bool) {
    let lane_done = s.pending && (!CLOCKED || result_valid);
    let st0 = if lane_done { retire_lane(s, result) } else { s };
    let launch = CLOCKED && st0.pending && !st0.submitted;
    let st1 = if launch { State { submitted: true, ..st0 } } else { st0 };

    let (w_addr, w_data, w_strb, _) = write_lane(st1);
    let need_lane_free = st1.phase == RECEIVE && (st1.stream == FIRST || st1.stream == SECOND);
    let rready = (st1.phase == RECEIVE && (!need_lane_free || !st1.pending)) || st1.phase == DRAIN;
    let arvalid = st1.phase == REQUEST;
    let awvalid = st1.phase == WRITE && !st1.aw_done;
    let wvalid = st1.phase == WRITE && !st1.w_done;
    let bready = st1.phase == RESPONSE;

    // A read can fail while the lane is busy. Its late result must not reach the next command.
    let failed = st1.phase == ERROR && !st1.pending;

    let bus_out = BusOut {
        ready: st1.phase == IDLE,
        done: st1.phase == DONE || failed,
        error: failed,
        arvalid,
        araddr: if arvalid { read_addr(st1) } else { u64:0 },
        arlen: if arvalid && read_is_two_beats(st1) { u8:1 } else { u8:0 },
        rready,
        awvalid,
        awaddr: if awvalid { w_addr } else { u64:0 },
        wvalid,
        wdata: if wvalid { w_data } else { Beat:0 },
        wstrb: if wvalid { w_strb } else { u32:0 },
        bready,
    };

    let next = match st1.phase {
        IDLE => if cmd.start { begin_command<TC>(cmd) } else { st1 },
        REQUEST => if bus.arready {
            State { phase: RECEIVE, two_beats: read_is_two_beats(st1), beat1: false, ..st1 }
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
                            stream: if has_second(st1) { SECOND_SCALE } else { COMMON },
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
                            after_beat(load_lane(st1, common, bus.rdata, false))
                        },
                        _ => {
                            let common = if st1.beat1 { st1.common1 } else { st1.common0 };
                            after_beat(load_lane(st1, common, bus.rdata, true))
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
                    else { after_write(st1) },
        DRAIN => if bus.rvalid && bus.rlast { State { phase: ERROR, ..st1 } } else { st1 },
        _ => if !cmd.start && !st1.pending { zero!<State>() } else { st1 },
    };

    (next, bus_out, launch, arvalid && read_is_weight(st1))
}

pub fn engine(state: State, cmd: Command, bus: BusIn, result: u24) -> (State, BusOut) {
    let (ns, bus_out, _, _) = step<false, false>(state, cmd, bus, result, true);
    (ns, bus_out)
}

pub fn scheduled(
    state: State, cmd: Command, bus: BusIn, result: u24, result_valid: bool,
) -> (State, BusOut, bool) {
    let (ns, bus_out, launch, _) = step<true, false>(state, cmd, bus, result, result_valid);
    (ns, bus_out, launch)
}

pub fn tc_engine(
    state: State, cmd: Command, bus: BusIn, result: u24, result_valid: bool,
) -> (State, BusOut, bool, bool) {
    step<true, true>(state, cmd, bus, result, result_valid)
}

#[test]
fn test_error_waits_for_pending_lane() {
    let busy = State { phase: ERROR, pending: true, submitted: true, ..zero!<State>() };
    let (waiting, bus, _) = scheduled(busy, zero!<Command>(), zero!<BusIn>(), u24:0, false);
    assert_eq((waiting.phase, waiting.pending), (ERROR, true));
    assert_eq((bus.ready, bus.done, bus.error), (false, false, false));

    let (idle, bus, _) = scheduled(waiting, zero!<Command>(), zero!<BusIn>(), u24:0x3f8000, true);
    assert_eq(idle, zero!<State>());
    assert_eq((bus.ready, bus.done, bus.error), (false, true, true));
}

#[test]
fn test_rejects_unaligned_and_high_dc_addr() {
    let bad = Command { start: true, m: u32:1, n: u32:1, k: u32:32, a_base: u64:1, ..zero!<Command>() };
    let (s, _, _, _) = tc_engine(zero!<State>(), bad, zero!<BusIn>(), u24:0, false);
    assert_eq(s.phase, ERROR);

    let high_dc = Command {
        start: true, m: u32:1, n: u32:1, k: u32:32, a_base: u64:1 << u32:40, ..zero!<Command>()
    };
    let (st2, _, _, _) = tc_engine(zero!<State>(), high_dc, zero!<BusIn>(), u24:0, false);
    assert_eq(st2.phase, ERROR);

    let high_b = Command {
        start: true, m: u32:1, n: u32:1, k: u32:32, b_base: u64:1 << u32:40, ..zero!<Command>()
    };
    let (st3, _, _, _) = tc_engine(zero!<State>(), high_b, zero!<BusIn>(), u24:0, false);
    assert_eq(st3.phase, REQUEST);
}
