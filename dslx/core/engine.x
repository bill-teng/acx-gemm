import axi;
import mxint8;

type MasterIn = axi::MasterIn;
type MasterOut = axi::MasterOut;
type ReaderIn = axi::ReaderIn;
type ReaderOut = axi::ReaderOut;
type Sharing = axi::Sharing;
type Beat = uN[256];

// The engine computes C in tiles of up to `tile_rows` rows and 32 columns, and each tile in
// segments of up to 32 blocks of K. For each segment it buffers the weights of every column once,
// then streams the rows of A past them in groups of up to 8.
//
// A step multiplies one block of one row with half of the tile's columns. The 8 lanes in gemm.v
// each have a MAC, and take two columns per step. The steps of a group go through the halves, then
// the rows, then the blocks. So a sum rests while the others have their turn, which gives the MAC
// time to finish it. The sums wait in a buffer between segments.
//
// Weights, activations and sums each have one or two banks. With two, the MACs use one bank while
// the next one fills, or while the sums of the last tile are written to C.
//
// Two readers fetch the weights at the same time. They take turns by 512-byte lines, and for the
// scales by columns. The buffer takes a beat from each of them in every cycle. So a beat always
// has a place to go, and neither reader waits for the other.
const TILE_COLUMNS = u32:32;
const GROUP_ROWS = u32:8;
const MAX_STEPS = u32:16;  // In flight. The queue of places in gemm.v holds this many.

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

// Where a sum is in the buffer of partial sums. The buffer returns 8 neighbouring columns.
struct Place {
    bank: u1,
    row: u6,
    column: u5,
}

struct WeightPlace {
    bank: u1,
    column: u5,
    block: u5,
}

struct ActPlace {
    bank: u1,
    row: u3,  // In its group
    block: u5,
}

struct Step {
    valid: bool,
    from_zero: bool,  // The sums start here
    weight_bank: u1,
    acts: ActPlace,
    sum_bank: u1, row: u6, half: u1,
    last_column: u5,  // Of the tile
}

// Controls the buffers and the MACs in gemm.v.
pub struct Buffers {
    // Stores the beat of each reader as weights or as their scales.
    fill_weights: bool[2], fill_weight_scales: bool[2], fill_places: WeightPlace[2],
    // Stores the beat on the bus.
    fill_acts: bool, fill_act_scales: bool, fill_place: ActPlace,
    step: Step,
    // Reads the finished sums around this one. They arrive one cycle later.
    word: Place,
}

const IDLE = u3:0;
const LOAD = u3:1;
const RUN = u3:2;
const DONE = u3:3;
const ERROR = u3:4;

const GEMM = u32:1;
const DESCRIPTOR_BYTES = u64:64;
const CHANNEL_BITS = u64:30;  // Of an address within a GDDR6 channel, which holds 1 GB
const WORD_BYTES = u64:3;  // Of one FP24 value of C
const MXINT8 = u32:1;  // The `output` of a descriptor. 0 is packed FP24.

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
    int8: bool,
    c_row_step: u64, sc_row_step: u64,
}

// Where the writes of C or of its scales are: the address of this tile's first row, and of this row.
struct Cursor {
    tile: u64,
    row: u64,
}

// One write for a word of C. FP24 writes every word. MXINT8 writes once the row of a tile is
// complete: its block of 32 bytes, and then the block's scale.
struct Write {
    valid: bool,
    addr: u64,
    data: Beat,
    strb: u32,
    more: bool,  // Another write of this word follows
}

// One segment of a tile's weights, or of one group of rows.
struct Bank {
    requested: bool,
    asked: u11, arrived: u11,  // Beats, including the scales
    last_block: u5,
    // Weights
    last_column: u5,
    first_segment: bool, last_segment: bool,
    // Activations
    row: u6, more_rows: u3,  // The first row of the group in the tile, and those after it
    last_row: bool,  // Has the last row of the tile
    last_tile: bool,  // Of these columns
    scale_row: u3, fill_row: u3, fill_block: u5,  // Where the next beats go
    odd: u1,  // Whether that row starts in the second half of a 64-byte line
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
    more_beats: u4,  // After the first one
    id: u3,
    column: u5, block: u5,  // Of the weights: the column in the tile, and the first block
    sharers: u6,
}

// What a read of weights fills.
struct Fill {
    is_scales: bool,
    place: WeightPlace,  // Of the first beat
    more_beats: u4,
}

// The reads in flight of one reader, which finish in order. They all have the same ID, and a NAP
// allows 16 of those (UG089 v1.3, p. 43).
struct Reader {
    fills: Fill[16], oldest: u4, reads: u5,
    beat: u4,  // How many beats of the oldest read have arrived
}

// One bank of partial sums, from the last step of its tile until every sum is in C.
struct Sums {
    closed: bool,
    full: bool,
    last_row: u6, last_column: u5,
    last_tile: bool,
}

struct Pending {
    sum_bank: u1,
    ends_tile: bool,
}

// Padded to 4096 bits to match gemm.v.in's state register.
pub struct State {
    phase: u3, failed: bool,
    queue_base: u64, count: u32,
    has_low: bool, low: Beat,
    job: Job,
    // Reads. Counts the bursts on the bus that have not finished.
    read: Read, reads: u10,
    weight_read: Read, readers: Reader[2],
    weights: Stream, acts: Stream,
    // Steps, which finish in order
    weight_bank: u1, act_bank: u1, sum_bank: u1, block: u5, row: u3, half: u1,
    pending: Pending[MAX_STEPS], oldest: u4, in_flight: u5,
    sums: Sums[2],
    // Writes
    word: Place, has_word: bool, second: bool, aw_done: bool, w_done: bool,
    c: Cursor, sc: Cursor, c_word: u64,  // Only FP24 uses c_word, and only MXINT8 uses sc
    bytes: Beat,  // The int8 values of this row up to the last word
    responses: u6,
    pad: uN[453],
}

// Starts reading the first descriptor of a queue. TC engines keep queues in DDR4.
fn fetch<TC: bool>(queue_base: u64, count: u32, slot: Slot) -> State {
    let dc_ok = !TC || ((queue_base >> u32:40) == u64:0);
    if (count != u32:0) && ((queue_base as u6) == u6:0) && dc_ok {
        let read = Read {
            valid: true, addr: queue_base, more_beats: u4:1, id: u3:0, column: u5:0, block: u5:0,
            sharers: slot.engines as u6
        };
        State { phase: LOAD, read, reads: u10:1, queue_base, count, ..zero!<State>() }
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

// Bytes from one vector of a matrix to the next, in its elements and in its scales.
fn strides(blocks: u32) -> (u64, u64) {
    ((blocks as u64) << u32:5, ((blocks as u64) + u64:31) & !u64:31)
}

// `left` neighbouring vectors of one matrix. `first` is the place of the first one in memory.
fn axis(base: u64, scale_base: u64, blocks: u32, first: u32, left: u32) -> Axis {
    let (stride, scale_stride) = strides(blocks);
    let first = first as u64;
    Axis {
        first: Vector {
            addr: base + first * stride, scale_addr: scale_base + first * scale_stride, left
        },
        step: Vector { addr: stride, scale_addr: scale_stride, left: u32:1 },
    }
}

// A burst ends at a line of this many beats. So a line of A comes from DDR4 in one go, and a burst of
// weights is as long as a NAP allows and never crosses 4 KB, which AXI forbids.
fn line_beats<WEIGHTS: bool>() -> u32 { if WEIGHTS { u32:16 } else { u32:2 } }
fn line_offset(addr: u64) -> u5 { (addr >> u32:5) as u5 }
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
    let output = (low >> u32:160) as u32;
    let a_base = (low >> u32:192) as u64;
    let b_base = high as u64;
    let sa_base = (high >> u32:64) as u64;
    let sb_base = (high >> u32:128) as u64;
    let c_base = (high >> u32:192) as u64;
    let dc_bases = a_base | sa_base | c_base;
    let dc_ok = !TC || ((dc_bases >> u32:40) == u64:0);
    let channel_ok = !TC || (((b_base | sb_base) >> CHANNEL_BITS) == u64:0);
    let valid = (kernel == GEMM) && (decode <= u32:1) && (output <= MXINT8) &&
                (m != u32:0) && (n != u32:0) && (k != u32:0) &&
                (((dc_bases | b_base | sb_base) as u5) == u5:0) && dc_ok && channel_ok;

    let blocks = ((k - u32:1) >> u32:5) + u32:1;
    let rows = axis(a_base, sa_base, blocks, u32:0, m);
    // An MXINT8 block of C holds 32 columns, so the TC that writes it must have all of them.
    let int8 = output == MXINT8;
    let unit_bits = if int8 { u32:5 } else { u32:0 };
    let share = split(n, unit_bits, slot);
    // A GDDR6 channel holds only the columns of its two TCs.
    let channel_first = if TC {
        split(n, unit_bits, Slot { index: slot.index & !u32:1, ..slot }).first
    } else {
        u32:0
    };
    let columns = axis(b_base, sb_base, blocks, share.first - channel_first, share.count);
    // MXINT8 lays out C as A is laid out, with K = N. Its scales follow its M rows.
    let (stride, sc_stride) = strides(((n - u32:1) >> u32:5) + u32:1);
    let row_bytes = if int8 { stride } else { (n as u64) * WORD_BYTES };
    let c_first = c_base + (share.first as u64) * if int8 { u64:1 } else { WORD_BYTES };
    let sc_first = c_base + (m as u64) * stride + ((share.first >> u32:5) as u64);
    if !valid {
        State { phase: ERROR, ..zero!<State>() }
    } else if share.count == u32:0 {
        finish_job<TC>(s, slot)
    } else {
        State {
            phase: RUN, queue_base: s.queue_base, count: s.count,
            job: Job {
                blocks, rows, columns, least: share.least, more: share.more, int8,
                c_row_step: row_bytes, sc_row_step: sc_stride,
            },
            weights: begin_stream(columns, rows), acts: begin_stream(rows, columns),
            c: Cursor { tile: c_first, row: c_first }, sc: Cursor { tile: sc_first, row: sc_first },
            c_word: c_first,
            ..zero!<State>()
        }
    }
}

// Whether this row of a tile is the last of its group. Groups have 8 rows. The last two share
// what is left, because a group of few rows would wait for its sums. So 9 rows run as 5 and 4.
fn ends_group(row: u32, tile_rows: u32) -> bool {
    let full = if tile_rows < u32:2 * GROUP_ROWS {
        u32:0
    } else {
        (tile_rows / GROUP_ROWS - u32:1) * GROUP_ROWS
    };
    let left = tile_rows - full;
    let first = if left <= GROUP_ROWS { left } else { (left + u32:1) >> u32:1 };
    let next = row + u32:1;
    if row < full { next % GROUP_ROWS == u32:0 } else { next == full + first || next == tile_rows }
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

// Makes the next read of a stream. A read stays within one line and one vector.
fn next_read<WEIGHTS: bool>(
    s: Stream, job: Job, slot: Slot, settings: Settings,
) -> (Stream, Read) {
    let axis = if WEIGHTS { job.columns } else { job.rows };
    let segment = s.block & !u32:31;
    let last_segment = job.blocks - segment <= u32:32;
    let last_block = if last_segment { (job.blocks - u32:1) as u5 } else { u5:31 };
    // Both count the beats after the first one, to the end of the line and of the segment.
    let line_end = line_beats<WEIGHTS>() as u4 - u4:1;
    let in_line = !(line_offset(s.vector.addr) + s.block as u5) as u4 & line_end;
    let in_segment = last_block - s.block as u5;
    let ends_vector = s.has_scales && in_segment <= in_line as u5;
    let more_beats = if ends_vector { in_segment as u4 } else { in_line };
    let next_block = s.block + more_beats as u32 + u32:1;
    let more = has_next(s.vector, axis.step);
    let vectors = if WEIGHTS { TILE_COLUMNS } else { settings.tile_rows };
    let last_vector = !more || s.index as u32 + u32:1 == vectors;
    let tile_rows = if s.tile.left < settings.tile_rows { s.tile.left } else { settings.tile_rows };
    let ends_bank =
        ends_vector && (last_vector || (!WEIGHTS && ends_group(s.index as u32, tile_rows)));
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
        more_beats: if s.has_scales { more_beats } else { u4:0 },
        id: s.bank ++ (!s.has_scales) as u1 ++ WEIGHTS as u1, column: s.index as u5,
        block: s.block as u5,
        sharers: if WEIGHTS { u6:0 } else { sharers as u6 },
    };
    let old = s.banks[s.bank];
    let starts_bank = old.asked == u11:0;
    let row = if starts_bank { s.index } else { old.row };
    let bank = Bank {
        requested: ends_bank,
        asked: old.asked + read.more_beats as u11 + u11:1,
        last_block,
        last_column: s.index as u5,
        first_segment: segment == u32:0, last_segment,
        row, more_rows: (s.index - row) as u3,
        last_row: last_vector, last_tile: !more,
        odd: if starts_bank { line_offset(s.vector.addr) as u1 } else { old.odd },
        ..old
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

fn is_scales(id: u3) -> bool { ((id >> u32:1) as u1) as bool }

fn reader_of(read: Read) -> u1 {
    if is_scales(read.id) { read.column as u1 } else { (line_offset(read.addr) >> u32:4) as u1 }
}

// Puts the next reads on the bus and in front of the readers once the last ones have been taken.
// Without readers of their own, the weights take turns with the activations on the bus.
fn request<TC: bool>(
    s: State, arready: bool, weights_arready: bool, slot: Slot, settings: Settings,
) -> State {
    let wants_weights = !s.failed && s.weights.active && !s.weights.banks[s.weights.bank].requested;
    let wants_acts = !s.failed && s.acts.active && !s.acts.banks[s.acts.bank].requested;
    let bus_free = !s.read.valid || arready;
    let readers_free = !s.weight_read.valid || weights_arready;
    let all_free = bus_free && readers_free;
    let takes_weights = wants_weights && if TC { readers_free } else {
        all_free && !(wants_acts && s.weight_read.valid)
    };
    let takes_acts = wants_acts && if TC { bus_free } else { all_free && !takes_weights };
    let (weights, weight_read) = next_read<true>(s.weights, s.job, slot, settings);
    let (acts, read) = next_read<false>(s.acts, s.job, slot, settings);
    State {
        weights: if takes_weights { weights } else { s.weights },
        weight_read: if takes_weights { weight_read } else {
            Read { valid: !readers_free, ..s.weight_read }
        },
        acts: if takes_acts { acts } else { s.acts },
        read: if takes_acts { read } else { Read { valid: !bus_free, ..s.read } },
        reads: s.reads + takes_acts as u10,
        ..s
    }
}

// Moves a reader past the beat that arrives, and adds the read that it has just sent. Room was set
// aside for every beat, so the engine never stalls a read.
fn next_reader(s: Reader, sends: bool, read: Read, port: ReaderIn) -> (Reader, bool) {
    let last = s.beat == s.fills[s.oldest].more_beats;
    let done = port.rvalid && last;
    let place = WeightPlace {
        bank: (read.id >> u32:2) as u1, column: read.column, block: read.block
    };
    let fill = Fill { is_scales: is_scales(read.id), place, more_beats: read.more_beats };
    let next = Reader {
        fills: if sends { update(s.fills, s.oldest + s.reads as u4, fill) } else { s.fills },
        oldest: s.oldest + done as u4,
        reads: s.reads + sends as u5 - done as u5,
        beat: if done { u4:0 } else { s.beat + port.rvalid as u4 },
    };
    (next, !port.rvalid || (port.rlast == last && port.rresp == u2:0))
}

// Counts the beats of both readers. They can be for different banks.
fn receive_weights(s: Stream, ports: ReaderIn[2], places: WeightPlace[2]) -> Stream {
    let banks = for (i, banks) in u32:0..u32:2 {
        let bank = banks[places[i].bank];
        let arrived = bank.arrived + ports[i].rvalid as u11;
        update(banks, places[i].bank, Bank { arrived, ..bank })
    }(s.banks);
    Stream { banks, ..s }
}

// Moves past the beat on the bus, which is for the activations. `odd_rows` tells whether a row has
// an odd number of blocks, so that the next one starts in the other half of a line.
fn receive_acts(s: Stream, id: u3, last: bool, odd_rows: u1) -> (Stream, bool) {
    let index = (id >> u32:2) as u1;
    let bank = Bank { arrived: s.banks[index].arrived + u11:1, ..s.banks[index] };
    let ends_row = bank.fill_block == bank.last_block;
    let ends_line = (bank.odd ^ bank.fill_block as u1) as bool;
    let (filled, expect_last) = if is_scales(id) {
        (Bank { scale_row: bank.scale_row + u3:1, ..bank }, true)
    } else if ends_row {
        let odd = bank.odd ^ odd_rows;
        (Bank { fill_row: bank.fill_row + u3:1, fill_block: u5:0, odd, ..bank }, true)
    } else {
        (Bank { fill_block: bank.fill_block + u5:1, ..bank }, ends_line)
    };
    (Stream { banks: update(s.banks, index, filled), ..s }, last == expect_last)
}

fn is_ready(bank: Bank) -> bool { bank.requested && bank.arrived == bank.asked }

fn free_bank(s: Stream, bank: u1) -> Stream {
    Stream { banks: update(s.banks, bank, zero!<Bank>()), ..s }
}

fn last_half(weights: Bank) -> u1 { (weights.last_column >> u32:4) as u1 }

// A sum comes around again after every other sum of its group has had its turn. So it is ready in
// time if fewer steps than that are running.
fn can_issue(s: State) -> bool {
    let weights = s.weights.banks[s.weight_bank];
    let acts = s.acts.banks[s.act_bank];
    let round = (acts.more_rows as u5 + u5:1) << last_half(weights);
    is_ready(weights) && is_ready(acts) && !s.sums[s.sum_bank].closed && !s.failed &&
    s.in_flight < round
}

fn next_step(s: State, issues: bool) -> Step {
    let weights = s.weights.banks[s.weight_bank];
    Step {
        valid: issues, from_zero: weights.first_segment && s.block == u5:0,
        weight_bank: s.weight_bank,
        acts: ActPlace { bank: s.act_bank, row: s.row, block: s.block },
        sum_bank: s.sum_bank, row: s.acts.banks[s.act_bank].row + s.row as u6, half: s.half,
        last_column: weights.last_column,
    }
}

// Moves past one step, and frees each bank after its last one.
fn issue(s: State, settings: Settings) -> State {
    let weights = s.weights.banks[s.weight_bank];
    let acts = s.acts.banks[s.act_bank];
    let ends_row = s.half == last_half(weights);
    let ends_block = ends_row && s.row == acts.more_rows;
    let ends_acts = ends_block && s.block == weights.last_block;
    let ends_weights = ends_acts && acts.last_row;
    let ends_tile = ends_weights && weights.last_segment;
    let sums = Sums {
        closed: true, full: false, last_row: acts.row + acts.more_rows as u6,
        last_column: weights.last_column, last_tile: acts.last_tile
    };
    State {
        half: if ends_row { u1:0 } else { u1:1 },
        row: if ends_block { u3:0 } else { s.row + ends_row as u3 },
        block: if ends_acts { u5:0 } else { s.block + ends_block as u5 },
        act_bank: if ends_acts { next_bank(s.act_bank, settings) } else { s.act_bank },
        acts: if ends_acts { free_bank(s.acts, s.act_bank) } else { s.acts },
        weight_bank: if ends_weights { next_bank(s.weight_bank, settings) } else { s.weight_bank },
        weights: if ends_weights { free_bank(s.weights, s.weight_bank) } else { s.weights },
        sum_bank: if ends_tile { next_bank(s.sum_bank, settings) } else { s.sum_bank },
        sums: if ends_tile { update(s.sums, s.sum_bank, sums) } else { s.sums },
        pending: update(s.pending, s.oldest + (s.in_flight as u4), Pending {
            sum_bank: s.sum_bank, ends_tile
        }),
        in_flight: s.in_flight + u5:1,
        ..s
    }
}

fn retire(s: State) -> State {
    let done = s.pending[s.oldest];
    let sums = s.sums[done.sum_bank];
    State {
        sums: update(s.sums, done.sum_bank, Sums { full: done.ends_tile, ..sums }),
        oldest: s.oldest + u4:1, in_flight: s.in_flight - u5:1,
        ..s
    }
}

// The write of an FP24 word at `offset`, or with `second`, of the bytes that cross into the next beat.
fn write_beat(offset: u64, second: bool, value: u24) -> Write {
    let first_byte = (offset & u64:31) as u32;
    if !second {
        let shift = first_byte << u32:3;
        let data = (value as Beat) << shift;
        let strb = match first_byte {
            u32:30 => u32:0x3 << u32:30,
            u32:31 => u32:0x1 << u32:31,
            _ => u32:0x7 << first_byte,
        };
        Write { valid: true, addr: offset & !u64:31, data, strb, more: first_byte >= u32:30 }
    } else {
        let addr = (offset & !u64:31) + u64:32;
        if first_byte == u32:30 {
            Write { valid: true, addr, data: (value >> u24:16) as Beat, strb: u32:0x1, more: false }
        } else {
            Write { valid: true, addr, data: (value >> u24:8) as Beat, strb: u32:0x3, more: false }
        }
    }
}

// Adds the int8 of the word to the bytes of its row. Column 0 starts from zero, so the columns
// that a row does not have stay zero.
fn gather(s: State, word: u24, scale: u8) -> Beat {
    let bytes = if s.word.column == u5:0 { Beat:0 } else { s.bytes };
    bytes | ((mxint8::to_int8(word, scale) as Beat) << (s.word.column ++ u3:0))
}

fn next_write(s: State, word: u24, scale: u8, bytes: Beat) -> Write {
    if !s.job.int8 {
        write_beat(s.c_word, s.second, word)
    } else if !s.second {
        let last = s.word.column == s.sums[s.word.bank].last_column;
        Write { valid: last, addr: s.c.row, data: bytes, strb: !u32:0, more: true }
    } else {
        let byte = s.sc.row as u5;
        Write {
            valid: true, addr: s.sc.row & !u64:31,
            data: (scale as Beat) << (byte ++ u3:0), strb: u32:1 << byte, more: false,
        }
    }
}

// Moves on to the next row. After the last rows of some columns, `width` bytes on to the next
// columns, at their first row.
fn next_row(c: Cursor, step: u64, width: u64, last_rows: bool) -> Cursor {
    let tile = if last_rows { c.tile + width } else { c.tile };
    Cursor { tile, row: if last_rows { tile } else { c.row + step } }
}

// Points the writes at the next word of C, and frees the bank after the last.
fn next_word(s: State, settings: Settings) -> State {
    let sums = s.sums[s.word.bank];
    if s.word.column != sums.last_column {
        State {
            word: Place { column: s.word.column + u5:1, ..s.word },
            c_word: s.c_word + WORD_BYTES, ..s
        }
    } else {
        let ends_sums = s.word.row == sums.last_row;
        let last_rows = ends_sums && sums.last_tile;
        let width = if s.job.int8 { TILE_COLUMNS as u64 } else { WORD_BYTES * TILE_COLUMNS as u64 };
        let c = next_row(s.c, s.job.c_row_step, width, last_rows);
        let sc = next_row(s.sc, s.job.sc_row_step, u64:1, last_rows);
        let moved = State { c, sc, c_word: c.row, ..s };
        if ends_sums {
            State {
                word: Place { bank: next_bank(s.word.bank, settings), ..zero!<Place>() },
                sums: update(s.sums, s.word.bank, zero!<Sums>()), ..moved
            }
        } else {
            State { word: Place { row: s.word.row + u6:1, column: u5:0, ..s.word }, ..moved }
        }
    }
}

// Sends writes one after another without waiting for their responses. A word without a write
// passes in one cycle.
fn can_write(s: State, w: Write) -> bool { s.has_word && w.valid && s.responses != u6:63 }
fn write(s: State, w: Write, bus: MasterIn, settings: Settings) -> State {
    let writing = can_write(s, w);
    let aw_done = s.aw_done || bus.awready;
    let w_done = s.w_done || bus.wready;
    let sent = writing && aw_done && w_done;
    let moved = if sent && w.more {
        State { second: true, aw_done: false, w_done: false, ..s }
    } else if sent || (s.has_word && !w.valid) {
        next_word(State { second: false, aw_done: false, w_done: false, ..s }, settings)
    } else if writing {
        State { aw_done, w_done, ..s }
    } else {
        s
    };
    State {
        responses: s.responses + (sent as u6) - (bus.bvalid as u6),
        failed: moved.failed || (bus.bvalid && bus.bresp != u2:0),
        ..moved
    }
}

// Without readers of their own, the weights come over the bus.
fn from_bus(bus: MasterIn) -> ReaderIn[2] {
    let port = ReaderIn { arready: bus.arready, rvalid: false, rresp: bus.rresp, rlast: bus.rlast };
    [
        ReaderIn { rvalid: bus.rvalid && bus.rid as u2 == u2:0b01, ..port },
        ReaderIn { rvalid: bus.rvalid && bus.rid as u2 == u2:0b11, ..port },
    ]
}

// Holds the result of a queue until all_done, when every engine that shares it has finished.
fn step<TC: bool>(
    s: State, cmd: Command, slot: Slot, settings: Settings, all_done: bool, bus: MasterIn,
    ports: ReaderIn[2], step_done: bool, word: u24, scale: u8,
) -> (State, Status, MasterOut, ReaderOut[2], Buffers) {
    let bytes = gather(s, word, scale);
    let w = next_write(s, word, scale, bytes);
    let status = Status {
        ready: s.phase == IDLE,
        done: s.phase == DONE || s.phase == ERROR,
        error: s.phase == ERROR,
        sharing: Sharing {
            sharers: s.read.sharers, absent: (s.failed || s.phase == ERROR) && !s.read.valid
        },
    };
    let ports = if TC { ports } else { from_bus(bus) };
    let bus = MasterIn { rvalid: bus.rvalid && (TC || !(bus.rid as u1 as bool)), ..bus };
    let reader = reader_of(s.weight_read);
    let asks = s.weight_read.valid && s.readers[reader].reads != u5:16;
    let to_reader = ReaderOut {
        arvalid: asks, araddr: s.weight_read.addr, arlen: s.weight_read.more_beats as u8
    };
    let to_readers = [
        ReaderOut { arvalid: TC && asks && reader == u1:0, ..to_reader },
        ReaderOut { arvalid: TC && asks && reader == u1:1, ..to_reader },
    ];
    let (offer, id) = if TC || !s.weight_read.valid {
        (s.read, s.read.id)
    } else {
        (Read { valid: asks, ..s.weight_read }, u1:0 ++ reader ++ u1:1)
    };
    let bus_out = MasterOut {
        arvalid: offer.valid, araddr: offer.addr, arlen: offer.more_beats as u8, arid: id,
        rready: true,
        awvalid: can_write(s, w) && !s.aw_done, awaddr: w.addr,
        wvalid: can_write(s, w) && !s.w_done, wdata: w.data, wstrb: w.strb,
        bready: true,
    };

    let sends = asks && ports[reader].arready;
    let (reader0, ok0) =
        next_reader(s.readers[0], sends && reader == u1:0, s.weight_read, ports[0]);
    let (reader1, ok1) =
        next_reader(s.readers[1], sends && reader == u1:1, s.weight_read, ports[1]);
    let fills = [s.readers[0].fills[s.readers[0].oldest], s.readers[1].fills[s.readers[1].oldest]];
    let places = [
        WeightPlace { block: fills[0].place.block + s.readers[0].beat as u5, ..fills[0].place },
        WeightPlace { block: fills[1].place.block + s.readers[1].beat as u5, ..fills[1].place },
    ];

    let filling = bus.rvalid && s.phase == RUN;
    let fill_bank = (bus.rid >> u32:2) as u1;
    let filled = s.acts.banks[fill_bank];
    let retired = if step_done { retire(s) } else { s };
    let issues = can_issue(retired);
    let moved = request<TC>(retired, bus.arready, sends, slot, settings);
    let moved = if issues { issue(moved, settings) } else { moved };
    let moved = write(moved, w, bus, settings);
    // In the next cycle the buffer returns the 8 columns around this cycle's word, if its bank is
    // already full. A word that is on the bus stays there after a failure.
    let on_bus = s.has_word && moved.word == s.word;
    let same_columns = Place { column: moved.word.column >> u32:3, ..moved.word } ==
                       Place { column: s.word.column >> u32:3, ..s.word };
    let has_word = same_columns && s.sums[moved.word.bank].full && moved.sums[moved.word.bank].full &&
                   (on_bus || !moved.failed);
    let moved = State { has_word, bytes: if s.has_word { bytes } else { s.bytes }, ..moved };
    let buffers = Buffers {
        fill_weights: [
            ports[0].rvalid && !fills[0].is_scales, ports[1].rvalid && !fills[1].is_scales
        ],
        fill_weight_scales: [
            ports[0].rvalid && fills[0].is_scales, ports[1].rvalid && fills[1].is_scales
        ],
        fill_places: places,
        fill_acts: filling && !is_scales(bus.rid), fill_act_scales: filling && is_scales(bus.rid),
        fill_place: ActPlace {
            bank: fill_bank, row: if is_scales(bus.rid) { filled.scale_row } else { filled.fill_row },
            block: filled.fill_block
        },
        step: next_step(s, issues),
        word: s.word,
    };
    let moved = State {
        reads: moved.reads - ((bus.rvalid && bus.rlast) as u10),
        weights: receive_weights(moved.weights, ports, places),
        readers: [reader0, reader1], failed: moved.failed || !ok0 || !ok1,
        ..moved
    };
    let (acts, acts_ok) = receive_acts(moved.acts, bus.rid, bus.rlast, s.job.blocks as u1);
    let read_failed = bus.rvalid && bus.rresp != u2:0;

    let idle = !s.read.valid && s.reads == u10:0 && !s.weight_read.valid &&
               s.readers[0].reads == u5:0 && s.readers[1].reads == u5:0 &&
               s.in_flight == u5:0 && !s.has_word && s.responses == u6:0;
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
            } else {
                State { acts, failed: moved.failed || read_failed || !acts_ok, ..moved }
            }
        },
        _ => if !cmd.start && all_done { zero!<State>() } else { s },
    };
    (next, status, bus_out, to_readers, buffers)
}

// Reads A and B over one bus. `ports` and the ReaderOuts have no use here.
pub fn engine(
    state: State, cmd: Command, slot: Slot, settings: Settings, all_done: bool, bus: MasterIn,
    ports: ReaderIn[2], step_done: bool, word: u24, scale: u8,
) -> (State, Status, MasterOut, ReaderOut[2], Buffers) {
    step<false>(state, cmd, slot, settings, all_done, bus, ports, step_done, word, scale)
}

pub fn tc_engine(
    state: State, cmd: Command, slot: Slot, settings: Settings, all_done: bool, bus: MasterIn,
    ports: ReaderIn[2], step_done: bool, word: u24, scale: u8,
) -> (State, Status, MasterOut, ReaderOut[2], Buffers) {
    step<true>(state, cmd, slot, settings, all_done, bus, ports, step_done, word, scale)
}

const ALONE = Slot { index: u32:0, engines: u32:1 };
const SETTINGS = Settings { tile_rows: u32:64, banks: u32:2 };

fn tc_step(s: State, cmd: Command, bus: MasterIn) -> (State, Status, MasterOut) {
    let ports = zero!<ReaderIn[2]>();
    let (s, status, bus, _, _) =
        tc_engine(s, cmd, ALONE, SETTINGS, true, bus, ports, false, u24:0, u8:0);
    (s, status, bus)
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
        phase: LOAD, reads: u10:1, queue_base: u64:64, count: u32:2, ..zero!<State>()
    };
    let (s, _, _) = tc_step(s, zero!<Command>(), first);
    let (s, _, _) = tc_step(s, zero!<Command>(), last);
    s
}

#[test]
fn test_fetches_descriptor_from_ddr() {
    let cmd = Command { start: true, queue_base: u64:64, count: u32:2 };
    let (s, _, _) = tc_step(zero!<State>(), cmd, zero!<MasterIn>());
    let ready = MasterIn { arready: true, ..zero!<MasterIn>() };
    let (s, _, bus) = tc_step(s, zero!<Command>(), ready);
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
        least: u32:11, more: u32:0, int8: false, c_row_step: u64:33, sc_row_step: u64:32,
    });
    assert_eq((s.c, s.c_word), (Cursor { tile: u64:0x60, row: u64:0x60 }, u64:0x60));
}

#[test]
fn test_lays_out_mxint8_c_as_a() {
    let output = Beat:1 << u32:160;
    let s = load(LOW | output, HIGH);
    assert_eq((s.phase, s.job.int8), (RUN, true));
    assert_eq((s.job.c_row_step, s.job.sc_row_step), (u64:32, u64:32));
    assert_eq((s.c.row, s.sc.row), (u64:0x60, u64:0x60 + u64:3 * u64:32));

    // The second of four engines gets the second of the 4 blocks that 97 columns make.
    let low = (MXINT8 ++ u32:1) as uN[128] ++ (u32:97 ++ u32:3 ++ u32:0 ++ GEMM);
    let slot = Slot { index: u32:1, engines: u32:4 };
    let fetched = State { phase: LOAD, count: u32:1, ..zero!<State>() };
    let s = begin_job<true>(fetched, low, HIGH, slot);
    assert_eq((s.job.columns.first.left, s.job.c_row_step), (u32:32, u64:128));
    assert_eq((s.c.row, s.sc.row), (u64:0x60 + u64:32, u64:0x60 + u64:3 * u64:128 + u64:1));

    // 33 blocks, so that a row has two beats of scales. The engines get 9, 8, 8 and 8 of them.
    let low = (MXINT8 ++ u32:1) as uN[128] ++ (u32:1056 ++ u32:5 ++ u32:0 ++ GEMM);
    let s = begin_job<true>(fetched, low, HIGH, slot);
    assert_eq((s.job.c_row_step, s.job.sc_row_step), (u64:1056, u64:64));
    assert_eq((s.c.row, s.sc.row), (u64:0x60 + u64:9 * u64:32, u64:0x60 + u64:5 * u64:1056 + u64:9));
    // The last two engines share a channel, so the last one's B follows the 8 blocks of the third.
    let last = Slot { index: u32:3, engines: u32:4 };
    let s = begin_job<true>(fetched, low, HIGH, last);
    assert_eq(s.job.columns.first.addr, u64:0xc0 + u64:8 * u64:32 * u64:32);
}

#[test]
fn test_queue_advances_until_the_last_job() {
    let written = State { phase: RUN, queue_base: u64:64, count: u32:2, ..zero!<State>() };
    let (s, _, _) = tc_step(written, zero!<Command>(), zero!<MasterIn>());
    assert_eq((s.phase, s.queue_base, s.count), (LOAD, u64:128, u32:1));
    assert_eq((s.read.valid, s.read.addr), (true, u64:128));
    let (s, _, _) =
        tc_step(State { count: u32:1, ..written }, zero!<Command>(), zero!<MasterIn>());
    assert_eq(s.phase, DONE);
}

#[test]
fn test_error_waits_for_the_bus_and_the_mac() {
    let nothing = zero!<MasterIn>();
    let busy = State {
        phase: RUN, reads: u10:1, responses: u6:1, in_flight: u5:1, ..zero!<State>()
    };
    let bad = MasterIn { bvalid: true, bresp: u2:2, ..nothing };
    let (s, _, _) = tc_step(busy, zero!<Command>(), bad);
    assert_eq((s.failed, s.responses), (true, u6:0));
    let last = MasterIn { rvalid: true, rlast: true, ..nothing };
    let (s, _, _) = tc_step(s, zero!<Command>(), last);
    let (s, _, _) = tc_step(s, zero!<Command>(), nothing);
    assert_eq((s.phase, s.reads, s.in_flight), (RUN, u10:0, u5:1));
    let (s, _, _, _, _) = tc_engine(
        s, zero!<Command>(), ALONE, SETTINGS, true, nothing, zero!<ReaderIn[2]>(), true, u24:0, u8:0);
    let (s, _, _) = tc_step(s, zero!<Command>(), nothing);
    let (s, status, _) = tc_step(s, zero!<Command>(), nothing);
    assert_eq((status.done, status.error), (true, true));
    assert_eq(s, zero!<State>());
}

fn start(queue_base: u64, count: u32) -> u3 {
    let cmd = Command { start: true, queue_base, count };
    let (s, _, _) = tc_step(zero!<State>(), cmd, zero!<MasterIn>());
    s.phase
}

#[test]
fn test_rejects_bad_queues() {
    assert_eq(start(u64:64, u32:0), ERROR);
    assert_eq(start(u64:32, u32:1), ERROR);
    assert_eq(start(u64:1 << u32:40, u32:1), ERROR);
    // Only TC engines limit the address.
    let cmd = Command { start: true, queue_base: u64:1 << u32:40, count: u32:1 };
    let (s, _, _, _, _) = engine(
        zero!<State>(), cmd, ALONE, SETTINGS, true, zero!<MasterIn>(), zero!<ReaderIn[2]>(), false,
        u24:0, u8:0);
    assert_eq(s.phase, LOAD);
}

#[test]
fn test_rejects_bad_descriptors() {
    assert_eq(load(LOW ^ Beat:1, HIGH).phase, ERROR);  // Kernel
    assert_eq(load(LOW | (Beat:2 << u32:32), HIGH).phase, ERROR);  // Decode
    assert_eq(load(LOW & !(Beat:0xffffffff << u32:64), HIGH).phase, ERROR);  // M
    assert_eq(load(LOW & !(Beat:0xffffffff << u32:96), HIGH).phase, ERROR);  // N
    assert_eq(load(LOW & !(Beat:0xffffffff << u32:128), HIGH).phase, ERROR);  // K
    assert_eq(load(LOW | (Beat:2 << u32:160), HIGH).phase, ERROR);  // Output
    assert_eq(load(LOW | (Beat:1 << u32:191), HIGH).phase, ERROR);  // Output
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
    let s = State { phase: LOAD, reads: u10:1, count: u32:1, ..zero!<State>() };
    let bad = MasterIn { rvalid: true, rresp: u2:2, ..zero!<MasterIn>() };
    let (s, _, _) = tc_step(s, zero!<Command>(), bad);
    let (s, _, _) = tc_step(s, zero!<Command>(), zero!<MasterIn>());
    assert_eq((s.phase, s.failed), (LOAD, true));
    let (s, _, _) = tc_step(s, zero!<Command>(), MasterIn { rlast: true, ..bad });
    let (s, _, _) = tc_step(s, zero!<Command>(), zero!<MasterIn>());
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

// Counts the MXINT8 blocks that one engine writes, and adds up their addresses and those of their
// scales.
fn int8_share(m: u32, n: u32, slot: Slot) -> (u32, u64, u64) {
    let low = (MXINT8 ++ u32:1) as uN[128] ++ (n ++ m ++ u32:0 ++ GEMM);
    let s = State { phase: LOAD, count: u32:1, ..zero!<State>() };
    let s = begin_job<true>(s, low, Beat:0, slot);
    if s.phase == DONE {
        (u32:0, u64:0, u64:0)
    } else {
        let rows = count(s.job.rows);
        let blocks = (s.job.columns.first.left + u32:31) >> u32:5;
        let writes = rows * blocks;
        let data = writes as u64 * s.c.row +
                   blocks as u64 * sum_below(rows) * s.job.c_row_step +
                   rows as u64 * sum_below(blocks) * u64:32;
        let scales = writes as u64 * s.sc.row +
                     blocks as u64 * sum_below(rows) * s.job.sc_row_step +
                     rows as u64 * sum_below(blocks);
        (writes, data, scales)
    }
}

fn check_int8_shares<ENGINES: u32>(m: u32, n: u32) {
    let (writes, data, scales) =
        for (index, (writes, data, scales)) in u32:0..ENGINES {
            let (w, d, s) = int8_share(m, n, Slot { index, engines: ENGINES });
            (writes + w, data + d, scales + s)
        }((u32:0, u64:0, u64:0));
    let blocks = (n + u32:31) >> u32:5;
    let stride = blocks as u64 * u64:32;
    let sc_stride = (blocks as u64 + u64:31) & !u64:31;
    let all = m * blocks;
    let rows_sum = blocks as u64 * sum_below(m);
    let blocks_sum = m as u64 * sum_below(blocks);
    assert_eq(writes, all);
    assert_eq(data, rows_sum * stride + blocks_sum * u64:32);
    assert_eq(scales, all as u64 * m as u64 * stride + rows_sum * sc_stride + blocks_sum);
}

#[test]
fn test_engines_share_the_blocks_of_an_mxint8_job() {
    check_int8_shares<u32:1>(u32:3, u32:70);
    check_int8_shares<u32:4>(u32:3, u32:129);  // More blocks than engines
    check_int8_shares<u32:4>(u32:3, u32:33);  // Fewer blocks than engines
    check_int8_shares<u32:5>(u32:2, u32:1056);  // Two beats of scales in a row
    check_int8_shares<u32:32>(u32:40, u32:31);
    check_int8_shares<u32:32>(u32:1, u32:1024);
}

fn mxint8_step(s: State, bus: MasterIn, word: u24) -> (State, MasterOut) {
    let (s, _, pins, _, _) = tc_engine(
        s, zero!<Command>(), ALONE, SETTINGS, true, bus, zero!<ReaderIn[2]>(), false, word, u8:127);
    (s, pins)
}

#[test]
fn test_writes_an_mxint8_block_and_then_its_scale() {
    // A tile of one row and three columns, which are block 33 of their row.
    let sums = Sums {
        closed: true, full: true, last_row: u6:0, last_column: u5:2, last_tile: true
    };
    let s = State {
        phase: RUN, has_word: true, sums: [sums, zero!<Sums>()],
        job: Job { int8: true, ..zero!<Job>() },
        c: Cursor { tile: u64:0x1000, row: u64:0x1000 },
        sc: Cursor { tile: u64:0x2021, row: u64:0x2021 },
        ..zero!<State>()
    };
    let nothing = zero!<MasterIn>();
    let (s, bus) = mxint8_step(s, nothing, u24:0x3f8000);
    assert_eq((bus.awvalid, bus.wvalid), (false, false));
    let (s, bus) = mxint8_step(s, nothing, u24:0xbf8000);
    assert_eq((bus.awvalid, bus.wvalid), (false, false));

    let block = (true, u64:0x1000, true, Beat:0x40c040, !u32:0);
    let (s, bus) = mxint8_step(s, nothing, u24:0x3f8000);
    assert_eq((bus.awvalid, bus.awaddr, bus.wvalid, bus.wdata, bus.wstrb), block);
    let (s, bus) = mxint8_step(s, MasterIn { awready: true, ..nothing }, u24:0x3f8000);
    assert_eq((bus.awvalid, bus.awaddr, bus.wvalid, bus.wdata, bus.wstrb), block);
    let (s, bus) = mxint8_step(s, MasterIn { wready: true, ..nothing }, u24:0x3f8000);
    assert_eq((bus.awvalid, bus.wvalid, bus.wdata, bus.wstrb), (false, true, block.3, block.4));

    let ready = MasterIn { awready: true, wready: true, ..nothing };
    let (s, bus) = mxint8_step(s, ready, u24:0x3f8000);
    assert_eq((bus.awvalid, bus.awaddr, bus.wvalid), (true, u64:0x2020, true));
    assert_eq((bus.wdata, bus.wstrb), (Beat:0x7f00, u32:2));
    let (s, bus) = mxint8_step(s, nothing, u24:0);
    assert_eq((bus.awvalid, bus.wvalid, s.has_word, s.responses), (false, false, false, u6:2));
}

#[test]
fn test_engine_without_a_share_skips_the_job() {
    let slot = Slot { index: u32:40, engines: u32:41 };
    let s = State { phase: LOAD, queue_base: u64:64, count: u32:2, ..zero!<State>() };
    let s = begin_job<true>(s, LOW, HIGH, slot);
    assert_eq((s.phase, s.queue_base, s.count), (LOAD, u64:128, u32:1));
    assert_eq(begin_job<true>(s, LOW, HIGH, slot).phase, DONE);
}

// The steps that start if no result ever comes back.
fn steps_in_flight(more_rows: u3, last_column: u5) -> u32 {
    let full = Bank {
        requested: true, last_column, more_rows, last_block: u5:31, ..zero!<Bank>()
    };
    let s = State {
        phase: RUN,
        weights: Stream { banks: [full, zero!<Bank>()], ..zero!<Stream>() },
        acts: Stream { banks: [full, zero!<Bank>()], ..zero!<Stream>() },
        ..zero!<State>()
    };
    let (_, issued) = for (_, (s, issued)) in u32:0..u32:20 {
        let (s, _, _, _, buffers) = tc_engine(
            s, zero!<Command>(), ALONE, SETTINGS, true, zero!<MasterIn>(), zero!<ReaderIn[2]>(),
            false, u24:0, u8:0);
        (s, issued + buffers.step.valid as u32)
    }((s, u32:0));
    issued
}

#[test]
fn test_a_sum_is_in_one_step_at_a_time() {
    assert_eq(steps_in_flight(u3:0, u5:15), u32:1);
    assert_eq(steps_in_flight(u3:0, u5:16), u32:2);
    assert_eq(steps_in_flight(u3:2, u5:0), u32:3);
    assert_eq(steps_in_flight(u3:7, u5:31), MAX_STEPS);
}

#[test]
fn test_cuts_rows_into_groups() {
    for (rows, ()) in u32:1..u32:65 {
        let (groups, _) = for (row, (groups, size)) in u32:0..u32:64 {
            let size = size + u32:1;
            if row >= rows {
                (groups, size)
            } else if ends_group(row, rows) {
                assert_eq(size <= GROUP_ROWS && (size >= u32:4 || size == rows), true);
                (groups + u32:1, u32:0)
            } else {
                (groups, size)
            }
        }((u32:0, u32:0));
        assert_eq(groups, (rows + u32:7) / GROUP_ROWS);
    }(())
}

#[test]
fn test_counts_the_beats_of_a_full_bank() {
    // 32 columns of 32 blocks, each with one beat of scales.
    let shape = u32:1024 ++ u32:32 ++ u32:1 ++ u32:0 ++ GEMM;
    let s = load(shape as Beat, Beat:0);
    let weights = for (_, weights) in u32:0..u32:200 {
        if weights.banks[0].requested {
            weights
        } else {
            next_read<true>(weights, s.job, ALONE, SETTINGS).0
        }
    }(s.weights);
    assert_eq((weights.banks[0].requested, weights.banks[0].asked), (true, u11:1056));
}

#[test]
fn test_result_waits_for_every_engine() {
    for (phase, ()) in [DONE, ERROR] {
        let ended = State { phase, ..zero!<State>() };
        let (pins, bus, ports) = (zero!<Command>(), zero!<MasterIn>(), zero!<ReaderIn[2]>());
        let (s, status, _, _, _) =
            engine(ended, pins, ALONE, SETTINGS, false, bus, ports, false, u24:0, u8:0);
        assert_eq((s, status.ready, status.done, status.error), (ended, false, true, phase == ERROR));
        let (s, _, _, _, _) =
            engine(ended, pins, ALONE, SETTINGS, true, bus, ports, false, u24:0, u8:0);
        assert_eq(s, zero!<State>());
    }(())
}
