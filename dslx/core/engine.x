import axi;

type MasterIn = axi::MasterIn;
type MasterOut = axi::MasterOut;
type Sharing = axi::Sharing;
type Beat = uN[256];

// The engine computes C in tiles of up to `tile_rows` rows and 32 columns, and each tile in segments of
// up to 32 blocks of K. For each segment it buffers the weights of every column once, then
// streams the rows of A past them. Every beat of A meets every column before the next one, so
// the sums of a tile take turns in the MAC. They wait in a buffer between segments.
//
// Weights, activations and sums each have one or two banks. With two, the MAC uses one bank while
// the next one fills, or while the sums of the last tile are written to C.
const TILE_COLUMNS = u32:32;
const MAX_MACS = u32:16;  // In flight. The queue of results in gemm.v holds this many.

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

// Sizes of the buffers in gemm.v. Tied to build-time constants.
pub struct Settings {
    tile_rows: u32,  // Rows of A that use the weights before they are replaced, up to 64
    banks: u32,  // 1 or 2
}

pub struct Status {
    ready: bool,
    done: bool,
    error: bool,
    sharing: Sharing,
}

// Where a sum is in the buffer of partial sums.
struct Place {
    bank: u1,
    row: u6,
    column: u5,
}

// Controls the buffers and the MAC in gemm.v. Every buffer returns what it reads one cycle later.
pub struct Buffers {
    // Stores the beat on the bus.
    fill_weights: bool, fill_weight_scales: bool, fill_acts: bool, fill_act_scales: bool,
    fill_bank: u1, fill_column: u5, fill_block: u5,
    // Starts a MAC, which adds to the sum at `place` or to zero.
    issue: bool, from_zero: bool,
    weight_bank: u1, act_bank: u1, block: u5, place: Place,
    // Stores the MAC's result.
    result_place: Place,
    // Reads a finished sum.
    word_place: Place,
}

const IDLE = u3:0;
const LOAD = u3:1;
const RUN = u3:2;
const DONE = u3:3;
const ERROR = u3:4;

const GEMM = u32:1;
const DESCRIPTOR_BYTES = u64:64;
const CHANNEL_BITS = u64:30;  // Of an address within a GDDR6 channel, which holds 1 GB
const WORD_BYTES = u64:3;  // Of one value of C

// A row of A or a column of B. Also the distance from one of this engine's vectors to the next.
struct Vector {
    addr: u64,
    scale_addr: u64,
    // Vectors from this one to the end. Engines take turns by row, so for rows this includes
    // those of other engines.
    left: u32,
}

struct Axis {
    first: Vector,
    step: Vector,
}

// The neighbouring vectors that one engine computes.
struct Share {
    first: u32,
    count: u32,
    least: u32,  // Vectors in the units that every engine has
    more: u32,  // Engines that have one unit more
}

struct Job {
    blocks: u32,
    rows: Axis, columns: Axis,
    // From the Share of the columns. Every engine has a tile left while fewer than `least` of this
    // engine's columns are done, and after that only the first `more` engines.
    least: u32, more: u32,
    c_row_step: u64,
}

// One segment of a tile's weights, or of one row of activations.
struct Bank {
    requested: bool,
    full: bool,
    last_column: u5,
    last_block: u5,
    odd: u1,  // Starts in the second half of a 64-byte line
    first_segment: bool, last_segment: bool,
    row: u6,
    last_row: bool,  // Of the tile
    last_tile: bool,  // Of these columns
    // What has arrived: the place of the next data beat, and the number of scale beats
    fill_column: u5, fill_block: u5, scales: u6,
}

// Walks through the reads that fill one kind of bank.
struct Stream {
    active: bool,
    tile: Vector,  // First vector of the tile
    vector: Vector,
    index: u6,  // Of the vector in the tile
    others_left: u32,  // Vectors of the other matrix from this tile to the end
    block: u32,
    has_scales: bool,
    bank: u1,
    banks: Bank[2],
}

struct Read {
    valid: bool,
    addr: u64,
    two_beats: bool,
    id: u3,
    sharers: u6,
}

// One bank of partial sums, from the last MAC of its tile until every sum is in C.
struct Sums {
    closed: bool,
    full: bool,
    last_row: u6, last_column: u5,
    last_tile: bool,
}

struct Pending {
    place: Place,
    ends_tile: bool,
}

// Padded to 4096 bits to match gemm.v.in's state register.
pub struct State {
    phase: u3, failed: bool,
    queue_base: u64, count: u32,
    has_low: bool, low: Beat,
    job: Job,
    // Reads. Counts the bursts that have not finished.
    read: Read, reads: u11,
    weights: Stream, acts: Stream,
    // MACs, which finish in order
    weight_bank: u1, act_bank: u1, sum_bank: u1, block: u5, column: u5,
    pending: Pending[MAX_MACS], oldest: u4, in_flight: u5,
    sums: Sums[2],
    // Writes
    word: Place, has_word: bool, split: bool, aw_done: bool, w_done: bool,
    c_tile: u64, c_row: u64, c_word: u64,
    responses: u6,
    pad: uN[1439],
}

// Starts reading the first descriptor of a queue. TC engines keep queues in DDR4.
fn fetch<TC: bool>(queue_base: u64, count: u32, slot: Slot) -> State {
    let dc_ok = !TC || ((queue_base >> u32:40) == u64:0);
    if (count != u32:0) && ((queue_base as u6) == u6:0) && dc_ok {
        let read = Read {
            valid: true, addr: queue_base, two_beats: true, id: u3:0, sharers: slot.engines as u6
        };
        State { phase: LOAD, read, reads: u11:1, queue_base, count, ..zero!<State>() }
    } else {
        State { phase: ERROR, ..zero!<State>() }
    }
}

// Moves on to the next descriptor, if there is one.
fn finish_job<TC: bool>(s: State, slot: Slot) -> State {
    if s.count > u32:1 {
        fetch<TC>(s.queue_base + DESCRIPTOR_BYTES, s.count - u32:1, slot)
    } else {
        State { phase: DONE, ..zero!<State>() }
    }
}

// Cuts `size` vectors into units of 2^unit_bits, and gives each engine the next run of units. No
// engine has more units than the one before it, or two more than any other. The last unit may be
// partial. A unit must divide TILE_COLUMNS, which `next_read` relies on.
fn split(size: u32, unit_bits: u32, slot: Slot) -> Share {
    let units = ((size - u32:1) >> unit_bits) + u32:1;
    let (least, more) = (units / slot.engines, units % slot.engines);
    let first_unit = slot.index * least + if slot.index < more { slot.index } else { more };
    let own = least + (slot.index < more) as u32;
    let first = first_unit << unit_bits;
    let count = if own == u32:0 {
        u32:0
    } else if first_unit + own == units {
        size - first
    } else {
        own << unit_bits
    };
    Share { first, count, least: least << unit_bits, more }
}

// `left` neighbouring vectors of one matrix. `first` is the place of the first one in memory.
fn axis(base: u64, scale_base: u64, blocks: u32, first: u32, left: u32) -> Axis {
    let stride = (blocks as u64) << u32:5;
    let scale_stride = ((blocks as u64) + u64:31) & !u64:31;
    let first = first as u64;
    Axis {
        first: Vector {
            addr: base + first * stride, scale_addr: scale_base + first * scale_stride, left
        },
        step: Vector { addr: stride, scale_addr: scale_stride, left: u32:1 },
    }
}

fn is_odd(addr: u64) -> u1 { (addr >> u32:5) as u1 }
fn has_next(v: Vector, step: Vector) -> bool { v.left > step.left }
fn next_bank(bank: u1, settings: Settings) -> u1 { bank ^ (settings.banks == u32:2) as u1 }
fn next_vector(v: Vector, step: Vector) -> Vector {
    Vector {
        addr: v.addr + step.addr, scale_addr: v.scale_addr + step.scale_addr,
        left: v.left - step.left,
    }
}

fn begin_stream(vectors: Axis, others: Axis) -> Stream {
    Stream {
        active: true, tile: vectors.first, vector: vectors.first,
        others_left: others.first.left, ..zero!<Stream>()
    }
}

fn begin_job<TC: bool>(s: State, low: Beat, high: Beat, slot: Slot) -> State {
    // host/gemm.hpp defines the format in memory. Prefill and decode run the same way.
    let kernel = low as u32;
    let decode = (low >> u32:32) as u32;
    let m = (low >> u32:64) as u32;
    let n = (low >> u32:96) as u32;
    let k = (low >> u32:128) as u32;
    let reserved = (low >> u32:160) as u32;
    let a_base = (low >> u32:192) as u64;
    let b_base = high as u64;
    let sa_base = (high >> u32:64) as u64;
    let sb_base = (high >> u32:128) as u64;
    let c_base = (high >> u32:192) as u64;
    let dc_bases = a_base | sa_base | c_base;
    let dc_ok = !TC || ((dc_bases >> u32:40) == u64:0);
    let channel_ok = !TC || (((b_base | sb_base) >> CHANNEL_BITS) == u64:0);
    let valid = (kernel == GEMM) && (decode <= u32:1) && (reserved == u32:0) &&
                (m != u32:0) && (n != u32:0) && (k != u32:0) &&
                (((dc_bases | b_base | sb_base) as u5) == u5:0) && dc_ok && channel_ok;

    let blocks = ((k - u32:1) >> u32:5) + u32:1;
    let rows = axis(a_base, sa_base, blocks, u32:0, m);
    let unit_bits = u32:0;
    let share = split(n, unit_bits, slot);
    // A GDDR6 channel holds only the columns of its two TCs.
    let channel_first = if TC {
        split(n, unit_bits, Slot { index: slot.index & !u32:1, ..slot }).first
    } else {
        u32:0
    };
    let columns = axis(b_base, sb_base, blocks, share.first - channel_first, share.count);
    let c_first = c_base + (share.first as u64) * WORD_BYTES;
    if !valid {
        State { phase: ERROR, ..zero!<State>() }
    } else if share.count == u32:0 {
        finish_job<TC>(s, slot)
    } else {
        State {
            phase: RUN, queue_base: s.queue_base, count: s.count,
            job: Job {
                blocks, rows, columns, least: share.least, more: share.more,
                c_row_step: (n as u64) * WORD_BYTES,
            },
            weights: begin_stream(columns, rows), acts: begin_stream(rows, columns),
            c_tile: c_first, c_row: c_first, c_word: c_first,
            ..zero!<State>()
        }
    }
}

// Moves a stream to its first read of the next tile. The tiles go down the rows, and then on to
// the next columns. So weights stay on their columns until the rows run out.
fn next_tile<WEIGHTS: bool>(s: Stream, job: Job, settings: Settings) -> Stream {
    let (axis, others) = if WEIGHTS { (job.columns, job.rows) } else { (job.rows, job.columns) };
    let others_step = others.step.left * if WEIGHTS { settings.tile_rows } else { TILE_COLUMNS };
    let more_others = s.others_left > others_step;
    let more = has_next(s.vector, axis.step);
    let next = next_vector(s.vector, axis.step);
    let (tile, others_left) = if WEIGHTS {
        if more_others { (s.tile, s.others_left - others_step) }
        else { (next, others.first.left) }
    } else {
        if more { (next, s.others_left) }
        else { (axis.first, s.others_left - others_step) }
    };
    Stream { active: more || more_others, tile, vector: tile, others_left, block: u32:0, ..s }
}

// Makes the next read of a stream. A read covers one 64-byte line at most.
fn next_read<WEIGHTS: bool>(
    s: Stream, job: Job, slot: Slot, settings: Settings,
) -> (Stream, Read) {
    let axis = if WEIGHTS { job.columns } else { job.rows };
    let segment = s.block & !u32:31;
    let first_odd = is_odd(s.vector.addr);
    let two_beats = s.has_scales && !(first_odd ^ (s.block as u1)) && (s.block as u5) != u5:31 &&
                    s.block + u32:1 < job.blocks;
    let next_block = s.block + if two_beats { u32:2 } else { u32:1 };
    let last_segment = job.blocks - segment <= u32:32;
    let ends_vector = s.has_scales && ((next_block as u5) == u5:0 || next_block == job.blocks);
    let more = has_next(s.vector, axis.step);
    let vectors = if WEIGHTS { TILE_COLUMNS } else { settings.tile_rows };
    let last_vector = !more || s.index as u32 + u32:1 == vectors;
    let ends_bank = ends_vector && (last_vector || !WEIGHTS);
    // All engines read the same rows, as long as they have a tile left.
    // Of this engine's columns, those in earlier tiles. With `more` 0, `least` may have wrapped to 0.
    let done = job.columns.first.left - s.others_left;
    let sharers = if done < job.least || job.more == u32:0 { slot.engines } else { job.more };

    let read = Read {
        valid: true,
        addr: if s.has_scales {
            s.vector.addr + ((s.block as u64) << u32:5)
        } else {
            s.vector.scale_addr + (segment as u64)
        },
        two_beats, id: s.bank ++ (!s.has_scales) as u1 ++ WEIGHTS as u1,
        sharers: if WEIGHTS { u6:0 } else { sharers as u6 },
    };
    let bank = Bank {
        requested: ends_bank,
        last_column: if WEIGHTS { s.index as u5 } else { u5:0 },
        last_block: if last_segment { (job.blocks - u32:1) as u5 } else { u5:31 },
        odd: if WEIGHTS { is_odd(s.tile.addr) } else { first_odd },
        first_segment: segment == u32:0, last_segment,
        row: s.index, last_row: last_vector, last_tile: !more,
        ..s.banks[s.bank]
    };
    let moved = Stream {
        banks: update(s.banks, s.bank, bank),
        bank: if ends_bank { next_bank(s.bank, settings) } else { s.bank },
        has_scales: !ends_vector, ..s
    };
    let next = if !s.has_scales {
        moved
    } else if !ends_vector {
        Stream { block: next_block, ..moved }
    } else if !last_vector {
        let vector = next_vector(s.vector, axis.step);
        Stream { vector, index: s.index + u6:1, block: segment, ..moved }
    } else if !last_segment {
        Stream { vector: s.tile, index: u6:0, block: next_block, ..moved }
    } else {
        next_tile<WEIGHTS>(Stream { index: u6:0, ..moved }, job, settings)
    };
    (next, read)
}

// Puts the next read on the bus once the last one has been taken. The streams take turns.
fn request(s: State, arready: bool, slot: Slot, settings: Settings) -> State {
    let weights = s.weights.active && !s.weights.banks[s.weights.bank].requested;
    let acts = s.acts.active && !s.acts.banks[s.acts.bank].requested;
    if s.read.valid && !arready {
        s
    } else if s.failed || !(weights || acts) {
        State { read: Read { valid: false, ..s.read }, ..s }
    } else if weights && !(acts && s.read.id as u1 as bool) {
        let (weights, read) = next_read<true>(s.weights, s.job, slot, settings);
        State { weights, read, reads: s.reads + u11:1, ..s }
    } else {
        let (acts, read) = next_read<false>(s.acts, s.job, slot, settings);
        State { acts, read, reads: s.reads + u11:1, ..s }
    }
}

// Moves past the beat on the bus. Room was set aside for it, so the engine never stalls a read.
fn receive(s: Stream, step: Vector, id: u3, last: bool) -> (Stream, bool) {
    let index = (id >> u32:2) as u1;
    let bank = s.banks[index];
    let is_scales = ((id >> u32:1) as u1) as bool;
    let odd = bank.odd ^ ((bank.fill_column as u1) & is_odd(step.addr)) ^ (bank.fill_block as u1);
    let ends_vector = bank.fill_block == bank.last_block;
    let filled = if is_scales {
        Bank { scales: bank.scales + u6:1, ..bank }
    } else {
        Bank {
            full: ends_vector && bank.requested && bank.fill_column == bank.last_column,
            fill_column: bank.fill_column + (ends_vector as u5),
            fill_block: if ends_vector { u5:0 } else { bank.fill_block + u5:1 },
            ..bank
        }
    };
    let expect_last = is_scales || odd as bool || ends_vector;
    (Stream { banks: update(s.banks, index, filled), ..s }, last == expect_last)
}

fn is_ready(bank: Bank) -> bool {
    bank.full && bank.scales == (bank.last_column as u6) + u6:1
}

fn free_bank(s: Stream, bank: u1) -> Stream {
    Stream { banks: update(s.banks, bank, zero!<Bank>()), ..s }
}

// A sum comes around again after every column has had its turn, so it is ready in time if fewer
// MACs than columns are running.
fn can_issue(s: State) -> bool {
    let weights = s.weights.banks[s.weight_bank];
    is_ready(weights) && is_ready(s.acts.banks[s.act_bank]) && !s.sums[s.sum_bank].closed && !s.failed &&
    s.in_flight <= weights.last_column && s.in_flight < MAX_MACS as u5
}

fn mac_place(s: State) -> Place {
    Place { bank: s.sum_bank, row: s.acts.banks[s.act_bank].row, column: s.column }
}

// Moves past one MAC, and frees each bank after its last one.
fn issue(s: State, settings: Settings) -> State {
    let weights = s.weights.banks[s.weight_bank];
    let acts = s.acts.banks[s.act_bank];
    let ends_block = s.column == weights.last_column;
    let ends_acts = ends_block && s.block == weights.last_block;
    let ends_weights = ends_acts && acts.last_row;
    let ends_tile = ends_weights && weights.last_segment;
    let sums = Sums {
        closed: true, full: false, last_row: acts.row, last_column: weights.last_column,
        last_tile: acts.last_tile
    };
    State {
        column: if ends_block { u5:0 } else { s.column + u5:1 },
        block: if ends_acts { u5:0 } else { s.block + (ends_block as u5) },
        act_bank: if ends_acts { next_bank(s.act_bank, settings) } else { s.act_bank },
        acts: if ends_acts { free_bank(s.acts, s.act_bank) } else { s.acts },
        weight_bank: if ends_weights { next_bank(s.weight_bank, settings) } else { s.weight_bank },
        weights: if ends_weights { free_bank(s.weights, s.weight_bank) } else { s.weights },
        sum_bank: if ends_tile { next_bank(s.sum_bank, settings) } else { s.sum_bank },
        sums: if ends_tile { update(s.sums, s.sum_bank, sums) } else { s.sums },
        pending: update(s.pending, s.oldest + (s.in_flight as u4), Pending {
            place: mac_place(s), ends_tile
        }),
        in_flight: s.in_flight + u5:1,
        ..s
    }
}

fn retire(s: State) -> State {
    let done = s.pending[s.oldest];
    let sums = s.sums[done.place.bank];
    State {
        sums: update(s.sums, done.place.bank, Sums { full: done.ends_tile, ..sums }),
        oldest: s.oldest + u4:1, in_flight: s.in_flight - u5:1,
        ..s
    }
}

fn write_beat(offset: u64, split: bool, value: u24) -> (u64, Beat, u32, bool) {
    let first_byte = (offset & u64:31) as u32;
    if !split {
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

// Points the writes at the next word of C, and frees the bank after the last.
fn next_word(s: State, settings: Settings) -> State {
    let sums = s.sums[s.word.bank];
    let next_row = s.c_row + s.job.c_row_step;
    let tile_bytes = WORD_BYTES * TILE_COLUMNS as u64;
    let next_tile = if sums.last_tile { s.c_tile + tile_bytes } else { s.c_tile };
    if s.word.column != sums.last_column {
        State {
            word: Place { column: s.word.column + u5:1, ..s.word },
            c_word: s.c_word + WORD_BYTES, ..s
        }
    } else if s.word.row != sums.last_row {
        State {
            word: Place { row: s.word.row + u6:1, column: u5:0, ..s.word },
            c_row: next_row, c_word: next_row, ..s
        }
    } else {
        let c_row = if sums.last_tile { next_tile } else { next_row };
        State {
            word: Place { bank: next_bank(s.word.bank, settings), ..zero!<Place>() },
            sums: update(s.sums, s.word.bank, zero!<Sums>()),
            c_tile: next_tile, c_row, c_word: c_row, ..s
        }
    }
}

// Sends writes one after another without waiting for their responses.
fn can_write(s: State) -> bool { s.has_word && s.responses != u6:63 }
fn write(s: State, needs_split: bool, bus: MasterIn, settings: Settings) -> State {
    let aw_done = s.aw_done || bus.awready;
    let w_done = s.w_done || bus.wready;
    let sent = can_write(s) && aw_done && w_done;
    let moved = if !can_write(s) {
        s
    } else if !sent {
        State { aw_done, w_done, ..s }
    } else if needs_split {
        State { split: true, aw_done: false, w_done: false, ..s }
    } else {
        next_word(State { split: false, aw_done: false, w_done: false, ..s }, settings)
    };
    State {
        responses: s.responses + (sent as u6) - (bus.bvalid as u6),
        failed: moved.failed || (bus.bvalid && bus.bresp != u2:0),
        ..moved
    }
}

// Holds the result of a queue until all_done, when every engine that shares it has finished.
fn step<TC: bool>(
    s: State, cmd: Command, slot: Slot, settings: Settings, all_done: bool, bus: MasterIn,
    result_valid: bool, word: u24,
) -> (State, Status, MasterOut, Buffers) {
    let (awaddr, wdata, wstrb, needs_split) = write_beat(s.c_word, s.split, word);
    let status = Status {
        ready: s.phase == IDLE,
        done: s.phase == DONE || s.phase == ERROR,
        error: s.phase == ERROR,
        sharing: Sharing {
            sharers: s.read.sharers, absent: (s.failed || s.phase == ERROR) && !s.read.valid
        },
    };
    let bus_out = MasterOut {
        arvalid: s.read.valid, araddr: s.read.addr, arlen: s.read.two_beats as u8,
        arid: s.read.id, rready: true,
        awvalid: can_write(s) && !s.aw_done, awaddr,
        wvalid: can_write(s) && !s.w_done, wdata, wstrb,
        bready: true,
    };
    let filling = bus.rvalid && s.phase == RUN;
    let (fill_bank, fill_scales) = ((bus.rid >> u32:2) as u1, ((bus.rid >> u32:1) as u1) as bool);
    let to_weights = bus.rid as u1 as bool;
    let bank = if to_weights { s.weights.banks[fill_bank] } else { s.acts.banks[fill_bank] };
    let issues = can_issue(s);
    let moved = request(s, bus.arready, slot, settings);
    let moved = if issues { issue(moved, settings) } else { moved };
    let moved = if result_valid { retire(moved) } else { moved };
    let moved = write(moved, needs_split, bus, settings);
    // The buffer returns this word in the next cycle, so its bank must already be full. A word that
    // is on the bus stays there after a failure.
    let on_bus = s.has_word && moved.word == s.word;
    let has_word = s.sums[moved.word.bank].full && moved.sums[moved.word.bank].full &&
                   (on_bus || !moved.failed);
    let moved = State { has_word, ..moved };
    let buffers = Buffers {
        fill_weights: filling && to_weights && !fill_scales,
        fill_weight_scales: filling && to_weights && fill_scales,
        fill_acts: filling && !to_weights && !fill_scales,
        fill_act_scales: filling && !to_weights && fill_scales,
        fill_bank, fill_column: if fill_scales { bank.scales as u5 } else { bank.fill_column },
        fill_block: bank.fill_block,
        issue: issues,
        from_zero: s.weights.banks[s.weight_bank].first_segment && s.block == u5:0,
        weight_bank: s.weight_bank, act_bank: s.act_bank, block: s.block, place: mac_place(s),
        result_place: s.pending[s.oldest].place,
        word_place: moved.word,
    };
    let moved = State { reads: moved.reads - ((bus.rvalid && bus.rlast) as u11), ..moved };
    let (weights, weights_ok) = receive(moved.weights, s.job.columns.step, bus.rid, bus.rlast);
    let (acts, acts_ok) = receive(moved.acts, s.job.rows.step, bus.rid, bus.rlast);
    let read_failed = bus.rvalid && bus.rresp != u2:0;

    let idle = !s.read.valid && s.reads == u11:0 && s.in_flight == u5:0 && !s.has_word &&
               s.responses == u6:0;
    let job_done = !s.weights.active && !s.acts.active &&
                   !s.weights.banks[u1:0].requested && !s.weights.banks[u1:1].requested &&
                   !s.sums[u1:0].closed && !s.sums[u1:1].closed;
    let next = match s.phase {
        IDLE => if cmd.start { fetch<TC>(cmd.queue_base, cmd.count, slot) } else { s },
        LOAD => {
            let failed = s.failed || read_failed || (bus.rvalid && bus.rlast != s.has_low);
            if idle && s.failed {
                State { phase: ERROR, ..zero!<State>() }
            } else if !bus.rvalid || failed {
                State { failed, ..moved }
            } else if !s.has_low {
                State { has_low: true, low: bus.rdata, ..moved }
            } else {
                begin_job<TC>(s, s.low, bus.rdata, slot)
            }
        },
        RUN => {
            if idle && s.failed {
                State { phase: ERROR, ..zero!<State>() }
            } else if idle && job_done {
                finish_job<TC>(s, slot)
            } else if !bus.rvalid {
                moved
            } else if to_weights {
                State { weights, failed: moved.failed || read_failed || !weights_ok, ..moved }
            } else {
                State { acts, failed: moved.failed || read_failed || !acts_ok, ..moved }
            }
        },
        _ => if !cmd.start && all_done { zero!<State>() } else { s },
    };
    (next, status, bus_out, buffers)
}

pub fn engine(
    state: State, cmd: Command, slot: Slot, settings: Settings, all_done: bool, bus: MasterIn,
    result_valid: bool, word: u24,
) -> (State, Status, MasterOut, Buffers) {
    step<false>(state, cmd, slot, settings, all_done, bus, result_valid, word)
}

pub fn tc_engine(
    state: State, cmd: Command, slot: Slot, settings: Settings, all_done: bool, bus: MasterIn,
    result_valid: bool, word: u24,
) -> (State, Status, MasterOut, Buffers) {
    step<true>(state, cmd, slot, settings, all_done, bus, result_valid, word)
}

const ALONE = Slot { index: u32:0, engines: u32:1 };
const SETTINGS = Settings { tile_rows: u32:64, banks: u32:2 };

fn tc_step(s: State, cmd: Command, bus: MasterIn) -> (State, Status, MasterOut, Buffers) {
    tc_engine(s, cmd, ALONE, SETTINGS, true, bus, false, u24:0)
}

#[test]
fn test_state_matches_the_register() { assert_eq(bit_count<State>(), u32:4096); }

// Each field of this descriptor has a different value.
const LOW = u32:0x22 ++ u32:0x2220 ++ u32:0 ++ u32:97 ++ u32:11 ++ u32:3 ++ u32:1 ++ GEMM;
const HIGH = u64:0x60 ++ u64:0x80 ++ u64:0xa0 ++ u64:0xc0;

fn load(low: Beat, high: Beat) -> State {
    let first = MasterIn { rvalid: true, rdata: low, ..zero!<MasterIn>() };
    let last = MasterIn { rvalid: true, rdata: high, rlast: true, ..zero!<MasterIn>() };
    let s = State {
        phase: LOAD, reads: u11:1, queue_base: u64:64, count: u32:2, ..zero!<State>()
    };
    let (s, _, _, _) = tc_step(s, zero!<Command>(), first);
    let (s, _, _, _) = tc_step(s, zero!<Command>(), last);
    s
}

#[test]
fn test_fetches_descriptor_from_ddr() {
    let cmd = Command { start: true, queue_base: u64:64, count: u32:2 };
    let (s, _, _, _) = tc_step(zero!<State>(), cmd, zero!<MasterIn>());
    let ready = MasterIn { arready: true, ..zero!<MasterIn>() };
    let (s, _, bus, _) = tc_step(s, zero!<Command>(), ready);
    assert_eq((bus.arvalid, bus.araddr, bus.arlen, bus.arid), (true, u64:64, u8:1, u3:0));
    assert_eq((s.phase, s.read.valid), (LOAD, false));

    let s = load(LOW, HIGH);
    assert_eq((s.phase, s.queue_base, s.count), (RUN, u64:64, u32:2));
    assert_eq(s.job, Job {
        blocks: u32:4,
        rows: Axis {
            first: Vector { addr: u64:0x2200002220, scale_addr: u64:0xa0, left: u32:3 },
            step: Vector { addr: u64:128, scale_addr: u64:32, left: u32:1 },
        },
        columns: Axis {
            first: Vector { addr: u64:0xc0, scale_addr: u64:0x80, left: u32:11 },
            step: Vector { addr: u64:128, scale_addr: u64:32, left: u32:1 },
        },
        least: u32:11, more: u32:0, c_row_step: u64:33,
    });
    assert_eq(s.c_word, u64:0x60);
}

#[test]
fn test_queue_advances_until_the_last_job() {
    let written = State { phase: RUN, queue_base: u64:64, count: u32:2, ..zero!<State>() };
    let (s, _, _, _) = tc_step(written, zero!<Command>(), zero!<MasterIn>());
    assert_eq((s.phase, s.queue_base, s.count), (LOAD, u64:128, u32:1));
    assert_eq((s.read.valid, s.read.addr), (true, u64:128));
    let (s, _, _, _) =
        tc_step(State { count: u32:1, ..written }, zero!<Command>(), zero!<MasterIn>());
    assert_eq(s.phase, DONE);
}

#[test]
fn test_error_waits_for_the_bus_and_the_mac() {
    let nothing = zero!<MasterIn>();
    let busy = State {
        phase: RUN, reads: u11:1, responses: u6:1, in_flight: u5:1, ..zero!<State>()
    };
    let bad = MasterIn { bvalid: true, bresp: u2:2, ..nothing };
    let (s, _, _, _) = tc_step(busy, zero!<Command>(), bad);
    assert_eq((s.failed, s.responses), (true, u6:0));
    let last = MasterIn { rvalid: true, rlast: true, ..nothing };
    let (s, _, _, _) = tc_step(s, zero!<Command>(), last);
    let (s, _, _, _) = tc_step(s, zero!<Command>(), nothing);
    assert_eq((s.phase, s.reads, s.in_flight), (RUN, u11:0, u5:1));
    let (s, _, _, _) = tc_engine(s, zero!<Command>(), ALONE, SETTINGS, true, nothing, true, u24:0);
    let (s, _, _, _) = tc_step(s, zero!<Command>(), nothing);
    let (s, status, _, _) = tc_step(s, zero!<Command>(), nothing);
    assert_eq((status.done, status.error), (true, true));
    assert_eq(s, zero!<State>());
}

fn start(queue_base: u64, count: u32) -> u3 {
    let cmd = Command { start: true, queue_base, count };
    let (s, _, _, _) = tc_step(zero!<State>(), cmd, zero!<MasterIn>());
    s.phase
}

#[test]
fn test_rejects_bad_queues() {
    assert_eq(start(u64:64, u32:0), ERROR);
    assert_eq(start(u64:32, u32:1), ERROR);
    assert_eq(start(u64:1 << u32:40, u32:1), ERROR);
    // Only TC engines limit the address.
    let cmd = Command { start: true, queue_base: u64:1 << u32:40, count: u32:1 };
    let (s, _, _, _) = engine(zero!<State>(), cmd, ALONE, SETTINGS, true, zero!<MasterIn>(), false, u24:0);
    assert_eq(s.phase, LOAD);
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
    assert_eq(load(LOW, HIGH | (Beat:1 << u32:232)).phase, ERROR);  // C beyond DDR4
    assert_eq(load(LOW, HIGH | (Beat:1 << u32:29)).phase, RUN);
    assert_eq(load(LOW, HIGH | (Beat:1 << u32:30)).phase, ERROR);  // B beyond its GDDR6 channel
    assert_eq(load(LOW, HIGH | (Beat:1 << u32:157)).phase, RUN);
    assert_eq(load(LOW, HIGH | (Beat:1 << u32:158)).phase, ERROR);  // B scales beyond theirs
}

#[test]
fn test_two_tcs_keep_their_columns_in_one_channel() {
    // Five engines split 12 columns of 33 blocks into 3, 3, 2, 2 and 2.
    let shape = u32:1056 ++ u32:12 ++ u32:1 ++ u32:0 ++ GEMM;
    let s = State { phase: LOAD, count: u32:1, ..zero!<State>() };
    let high = u64:0 ++ u64:0x8000 ++ u64:0 ++ u64:0x1000;
    let columns_before = u64[5]:[0, 3, 0, 2, 0];
    for (index, ()) in u32:0..u32:5 {
        let slot = Slot { index, engines: u32:5 };
        let v = begin_job<true>(s, uN[96]:0 ++ shape, high, slot).job.columns.first;
        let before = columns_before[index];
        assert_eq(v.addr, u64:0x1000 + before * u64:1056);
        assert_eq(v.scale_addr, u64:0x8000 + before * u64:64);
    }(());
    // One memory holds all columns for engines with AXI ports of their own.
    let slot = Slot { index: u32:3, engines: u32:5 };
    let v = begin_job<false>(s, uN[96]:0 ++ shape, high, slot).job.columns.first;
    assert_eq((v.addr, v.scale_addr), (u64:0x1000 + u64:8 * u64:1056, u64:0x8000 + u64:8 * u64:64));
}

#[test]
fn test_fetch_error_drains_the_burst() {
    let s = State { phase: LOAD, reads: u11:1, count: u32:1, ..zero!<State>() };
    let bad = MasterIn { rvalid: true, rresp: u2:2, ..zero!<MasterIn>() };
    let (s, _, _, _) = tc_step(s, zero!<Command>(), bad);
    let (s, _, _, _) = tc_step(s, zero!<Command>(), zero!<MasterIn>());
    assert_eq((s.phase, s.failed), (LOAD, true));
    let (s, _, _, _) = tc_step(s, zero!<Command>(), MasterIn { rlast: true, ..bad });
    let (s, _, _, _) = tc_step(s, zero!<Command>(), zero!<MasterIn>());
    assert_eq(s.phase, ERROR);
}

fn count(axis: Axis) -> u32 {
    let (vectors, _) = for (_, (vectors, v)) in u32:0..u32:64 {
        if has_next(v, axis.step) { (vectors + u32:1, next_vector(v, axis.step)) }
        else { (vectors, v) }
    }((u32:1, axis.first));
    vectors
}

fn sum_below(x: u32) -> u64 { ((x * (x - u32:1)) >> u32:1) as u64 }

// Counts the C words that one engine writes, and adds up their offsets into C.
fn share(m: u32, n: u32, slot: Slot) -> (u32, u64) {
    let shape = n ++ m ++ u32:0 ++ GEMM;
    let s = State { phase: LOAD, count: u32:1, ..zero!<State>() };
    let s = begin_job<true>(s, (u32:1 as uN[128]) ++ shape, Beat:0, slot);
    if s.phase == DONE {
        (u32:0, u64:0)
    } else {
        let (rows, columns) = (count(s.job.rows), count(s.job.columns));
        (rows * columns, (rows * columns) as u64 * s.c_word +
         columns as u64 * sum_below(rows) * s.job.c_row_step +
         rows as u64 * sum_below(columns) * WORD_BYTES)
    }
}

fn check_split<ENGINES: u32>(size: u32, unit_bits: u32) {
    let unit = u64:1 << unit_bits;
    let units = ((size as u64 + unit - u64:1) >> unit_bits) as u32;
    let (end, _) = for (index, (end, previous)) in u32:0..ENGINES {
        let share = split(size, unit_bits, Slot { index, engines: ENGINES });
        let own = ((share.count as u64 + unit - u64:1) >> unit_bits) as u32;
        assert_eq(own == units / ENGINES || own == units / ENGINES + u32:1, true);
        assert_eq(own <= previous, true);
        if share.count != u32:0 {
            assert_eq((share.first, share.first as u64 & (unit - u64:1)), (end, u64:0));
        } else {};
        (end + share.count, own)
    }((u32:0, units));
    assert_eq(end, size);
}

#[test]
fn test_splits_into_neighbouring_units() {
    for (size, ()) in u32[8]:[1, 31, 32, 33, 129, 1024, 1056, 0xffffffff] {
        for (unit_bits, ()) in u32[2]:[0, 5] {
            check_split<u32:1>(size, unit_bits);
            check_split<u32:5>(size, unit_bits);
            check_split<u32:32>(size, unit_bits);
        }(())
    }(())
}

// Compares `sharers` with a count of the engines that have a column left, for every pass of
// every engine.
fn check_sharers<ENGINES: u32>(n: u32, unit_bits: u32) {
    for (index, ()) in u32:0..ENGINES {
        let slot = Slot { index, engines: ENGINES };
        let share = split(n, unit_bits, slot);
        let rows = axis(u64:0, u64:0, u32:1, u32:0, u32:1);
        let columns = axis(u64:0, u64:0, u32:1, share.first, share.count);
        let job = Job {
            blocks: u32:1, rows, columns, least: share.least, more: share.more, ..zero!<Job>()
        };
        let acts = begin_stream(rows, columns);
        for (pass, ()) in u32:0..u32:1056 / TILE_COLUMNS {
            let done = pass * TILE_COLUMNS;
            if done < share.count {
                let taking = for (other, taking) in u32:0..ENGINES {
                    let theirs = split(n, unit_bits, Slot { index: other, engines: ENGINES });
                    taking + (theirs.count > done) as u32
                }(u32:0);
                let stream = Stream { others_left: share.count - done, ..acts };
                let (_, read) = next_read<false>(stream, job, slot, SETTINGS);
                assert_eq(read.sharers as u32, taking);
            } else {};
        }(())
    }(())
}

#[test]
fn test_sharers_are_the_engines_with_a_tile_left() {
    for (n, ()) in u32[8]:[1, 31, 32, 33, 129, 515, 1024, 1056] {
        for (unit_bits, ()) in u32[2]:[0, 5] {
            check_sharers<u32:1>(n, unit_bits);
            check_sharers<u32:5>(n, unit_bits);
            check_sharers<u32:32>(n, unit_bits);
        }(())
    }(());
    // `least` wraps to 0.
    check_sharers<u32:1>(u32:0xffffffff, u32:5);
}

#[test]
fn test_engines_that_split_the_columns_share_the_rows() {
    // Four engines split 131 columns. Only the first three have columns in a second tile.
    let shape = u32:4 * u32:32 + u32:3 ++ u32:1 ++ u32:0 ++ GEMM;
    let slot = Slot { index: u32:1, engines: u32:4 };
    let s = State { phase: LOAD, count: u32:1, ..zero!<State>() };
    let s = begin_job<true>(s, (u32:1 as uN[128]) ++ shape, Beat:0, slot);
    let (_, read) = next_read<true>(s.weights, s.job, slot, SETTINGS);
    assert_eq(read.sharers, u6:0);
    let sharers = for (i, sharers) in u32:0..u32:2 {
        let acts = Stream { others_left: s.acts.others_left - i * TILE_COLUMNS, ..s.acts };
        let (_, read) = next_read<false>(acts, s.job, slot, SETTINGS);
        update(sharers, i, read.sharers)
    }(u6[2]:[0, ...]);
    assert_eq(sharers, u6[2]:[4, 3]);
}

fn check_shares<ENGINES: u32>(m: u32, n: u32, most: u32) {
    let (words, sum) = for (index, (words, sum)) in u32:0..ENGINES {
        let (w, o) = share(m, n, Slot { index, engines: ENGINES });
        assert_lt(w, most + u32:1);
        (words + w, sum + o)
    }((u32:0, u64:0));
    let all = (m * n) as u64;
    assert_eq((words, sum), (m * n, u64:3 * all * (all - u64:1) / u64:2));
}

#[test]
fn test_engines_share_a_job() {
    check_shares<u32:1>(u32:3, u32:7, u32:21);
    check_shares<u32:3>(u32:4, u32:5, u32:8);  // Two columns at most
    check_shares<u32:4>(u32:3, u32:9, u32:9);  // Three columns at most
    check_shares<u32:5>(u32:4, u32:2, u32:4);  // Three engines have nothing to do
    check_shares<u32:32>(u32:1, u32:40, u32:2);
}

#[test]
fn test_engine_without_a_share_skips_the_job() {
    let slot = Slot { index: u32:40, engines: u32:41 };
    let s = State { phase: LOAD, queue_base: u64:64, count: u32:2, ..zero!<State>() };
    let s = begin_job<true>(s, LOW, HIGH, slot);
    assert_eq((s.phase, s.queue_base, s.count), (LOAD, u64:128, u32:1));
    assert_eq(begin_job<true>(s, LOW, HIGH, slot).phase, DONE);
}

#[test]
fn test_at_most_16_macs_run_at_once() {
    // Both banks of operands are full, and no result comes back.
    let weights = Bank {
        requested: true, full: true, last_column: u5:31, scales: u6:32, ..zero!<Bank>()
    };
    let acts = Bank { full: true, scales: u6:1, ..zero!<Bank>() };
    let s = State {
        phase: RUN,
        weights: Stream { banks: [weights, zero!<Bank>()], ..zero!<Stream>() },
        acts: Stream { banks: [acts, zero!<Bank>()], ..zero!<Stream>() },
        ..zero!<State>()
    };
    let (s, issued) = for (_, (s, issued)) in u32:0..u32:20 {
        let (s, _, _, buffers) = tc_step(s, zero!<Command>(), zero!<MasterIn>());
        (s, issued + buffers.issue as u32)
    }((s, u32:0));
    assert_eq((issued, s.in_flight), (u32:16, u5:16));
}

#[test]
fn test_counts_the_bursts_of_two_full_banks() {
    // One row by 64 columns of 32 blocks. A and B start in the second half of a 64-byte line, so
    // each vector takes 17 bursts of data and one of scales.
    let shape = u32:1024 ++ u32:64 ++ u32:1 ++ u32:0 ++ GEMM;
    let low = (u64:32 as uN[64]) ++ (u32:0 ++ shape);
    let high = u64:0 ++ u64:0 ++ u64:0 ++ u64:32;
    let s = load(low, high);
    let ready = MasterIn { arready: true, ..zero!<MasterIn>() };
    let s = for (_, s) in u32:0..u32:1200 {
        let (s, _, _, _) = tc_step(s, zero!<Command>(), ready);
        s
    }(s);
    assert_eq((s.read.valid, s.reads), (false, u11:1188));
}

#[test]
fn test_result_waits_for_every_engine() {
    for (phase, ()) in [DONE, ERROR] {
        let ended = State { phase, ..zero!<State>() };
        let (pins, bus) = (zero!<Command>(), zero!<MasterIn>());
        let (s, status, _, _) = engine(ended, pins, ALONE, SETTINGS, false, bus, false, u24:0);
        assert_eq((s, status.ready, status.done, status.error), (ended, false, true, phase == ERROR));
        let (s, _, _, _) = engine(ended, pins, ALONE, SETTINGS, true, bus, false, u24:0);
        assert_eq(s, zero!<State>());
    }(())
}
