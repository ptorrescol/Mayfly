//! Evaluation by a small neural network, of the kind called NNUE.
//!
//! The network gets 768 yes-or-no inputs: "is there a white knight on
//! f3?", for each of the 12 pieces and 64 squares. Every input that is on
//! adds its own row of numbers to `HIDDEN` sums, the accumulator. The sums
//! are clipped and squared, and a second set of weights turns them into
//! the score.
//!
//! There are two accumulators, one as White sees the board and one as
//! Black does (upside down, colours swapped). The side to move always goes
//! first, so the network knows whose turn it is and treats both colours
//! alike.
//!
//! What a piece is worth depends a lot on where the kings are: a knight on
//! f5 is a danger to a king on g8 and none to one on c8. So each side's
//! rows also depend on its own king. The squares it can stand on fall into
//! groups, and every group has a full set of rows of its own. To need fewer
//! of them, a side whose king is on the right half of the board sees left
//! and right swapped.
//!
//! The trick that makes it fast: a move only switches two to four inputs.
//! So instead of adding up all the rows again, the accumulator is copied
//! from the position before the move and changed by those few rows. That
//! waits until the position really needs an evaluation, because many are
//! cut off without one.
//!
//! When a king moves to another group or across the middle, all the rows of
//! its side change. Then the sums start again from the last position seen
//! with that king placement, which is kept, as most pieces are still where
//! they were.
//!
//! The first `WIDTH` sums also get inputs that say which piece attacks or
//! protects which other one (see `threats.rs`). A move switches more of
//! those, so they cost a good part of the time.
//!
//! The score has two parts. One comes straight from the sums. The other
//! goes through two small layers first, with `SMALL_A` and `SMALL_B`
//! numbers, so that the network can combine what the sums have noticed.
//!
//! The arithmetic is in whole numbers, except in the last small layers.
//! The first layer is scaled by `QA` and the second by `QB`.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::mem::MaybeUninit;
use std::sync::LazyLock;

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::moves::Move;
use crate::threats::{self, Attacks, List};
use crate::types::{Color, Piece, PieceKind, Square};

/// The trained network. "MAYFLYN2", the number of hidden sums, the scale,
/// the number of king groups, 12 unused bytes, the group of each square on
/// the left half of the board (a1 to d1, then a2 and so on), the weights.
static FILE: &[u8] = include_bytes!("network.bin");
const HEADER: usize = 64;
/// Only so many of the sums, the first ones, look at the attacks.
const WIDTH: usize = 256;
/// One byte per weight: a row for each attack input. Starts at a multiple of
/// 64 for the same reason as `Row`, which makes Mayfly about 1% faster.
static THREATS: &[u8] = &Aligned(*include_bytes!("threats.bin")).0;

#[repr(C, align(64))]
struct Aligned<const N: usize>([u8; N]);

/// The small layers: `SMALL_A` rows of `2 * HIDDEN` bytes for each bucket,
/// then the 32-bit floats of each.
static LAYERS: &[u8] = include_bytes!("layers.bin");
const SMALL_A: usize = 16;
const SMALL_B: usize = 32;

/// Reads a number of the header while compiling, so that another network
/// only needs another file.
const fn header(at: usize) -> usize {
    let file = include_bytes!("network.bin");
    u32::from_le_bytes([file[at], file[at + 1], file[at + 2], file[at + 3]]) as usize
}

const INPUTS: usize = 768;
/// The second layer comes in eight versions, chosen by how many pieces are
/// left: an endgame needs other weights than an opening.
const BUCKETS: usize = 8;
/// How many sums each accumulator has.
const HIDDEN: usize = header(8);
/// How many sets of rows there are for the king's squares.
const KING_GROUPS: usize = header(16);

const QA: i32 = 255;
const QB: i32 = 64;
/// Far from the mate scores, whatever the network says.
const MAX_SCORE: i32 = 10_000;

/// Starts at a multiple of 64, the size of a block of the processor's
/// fast memory.
#[derive(Clone)]
#[repr(C, align(64))]
struct Row([i16; HIDDEN]);

struct Network {
    /// `INPUTS` rows for each king group.
    inputs: Vec<Row>,
    king_groups: [u8; 32],
    /// What the sums start from.
    bias: Row,
    /// For each bucket, the side to move and then the opponent.
    outputs: Vec<[Row; 2]>,
    output_bias: [i32; BUCKETS],
    scale: i64,
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
    tops: Vec<Top>,
}

static NETWORK: LazyLock<Network> = LazyLock::new(|| Network::read(FILE));

/// Reads the network now. Otherwise the first move of the first game
/// would have to wait for it.
pub fn prepare() {
    LazyLock::force(&NETWORK);
    assert_eq!(threats::TABLES.size * WIDTH, THREATS.len());
}

impl Network {
    fn read(file: &[u8]) -> Network {
        const ROWS: usize = KING_GROUPS * INPUTS;
        let word = |at: usize| i32::from_le_bytes(file[at..at + 4].try_into().unwrap());
        let row = |index: usize| {
            let start = HEADER + 2 * HIDDEN * index;
            Row(std::array::from_fn(|i| {
                i16::from_le_bytes([file[start + 2 * i], file[start + 2 * i + 1]])
            }))
        };
        let end = HEADER + 2 * HIDDEN * (ROWS + 1 + 2 * BUCKETS);
        assert!(file.starts_with(b"MAYFLYN2") && file.len() == end + 4 * BUCKETS);
        Network {
            inputs: (0..ROWS).map(row).collect(),
            king_groups: file[32..64].try_into().unwrap(),
            bias: row(ROWS),
            outputs: (0..BUCKETS)
                .map(|b| [row(ROWS + 1 + 2 * b), row(ROWS + 2 + 2 * b)])
                .collect(),
            output_bias: std::array::from_fn(|b| word(end + 4 * b)),
            scale: word(12) as i64,
            #[cfg(target_arch = "x86_64")]
            avx2: has_avx2(),
            tops: read_tops(LAYERS),
        }
    }

    fn threat_row(&self, input: usize) -> &'static [i8; WIDTH] {
        assert!(input < THREATS.len() / WIDTH);
        // Safe because of the check, and any byte is an i8.
        unsafe { &*THREATS.as_ptr().add(input * WIDTH).cast() }
    }

    fn row(&self, view: View, (piece, square): Input) -> &Row {
        let (color, square) = match view.side {
            Color::White => (piece.color, square.index()),
            Color::Black => (piece.color.flip(), square.index() ^ 56),
        };
        let input = (color.index() * 6 + piece.kind.index()) * 64 + (square ^ view.swap());
        &self.inputs[view.group as usize * INPUTS + input]
    }
}

/// How a side sees the board. It depends on where its king stands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct View {
    side: Color,
    /// Which set of rows it uses.
    group: u8,
    /// Whether left and right are swapped.
    swapped: bool,
}

/// How many different views a side can have.
const VIEWS: usize = 2 * KING_GROUPS;

impl View {
    fn new(side: Color, king: Square) -> View {
        let square = match side {
            Color::White => king.index(),
            Color::Black => king.index() ^ 56,
        };
        let swapped = square & 4 != 0;
        let file = if swapped {
            7 - (square & 7)
        } else {
            square & 7
        };
        View {
            side,
            group: NETWORK.king_groups[(square >> 3) * 4 + file],
            swapped,
        }
    }

    fn of(board: &Board) -> [View; 2] {
        Color::ALL.map(|side| View::new(side, board.king_square(side)))
    }

    fn index(self) -> usize {
        self.group as usize * 2 + self.swapped as usize
    }

    /// Flipping these bits of a square's number swaps left and right.
    fn swap(self) -> usize {
        if self.swapped { 7 } else { 0 }
    }

    /// The same, also turning the board for Black.
    fn turn(self) -> usize {
        self.swap() ^ (56 * self.side.index())
    }
}

/// The input that is on for `piece` standing on `square`.
type Input = (Piece, Square);

/// The inputs a move switches off and on: at most two of each.
#[derive(Clone, Copy, Default)]
struct Change {
    off: [Option<Input>; 2],
    on: [Option<Input>; 2],
}

impl Change {
    /// `board` is the position before the move.
    fn new(board: &Board, mv: Move) -> Change {
        let (from, to) = (mv.from(), mv.to());
        let piece = board.piece_on(from).unwrap();
        let after = Piece::new(piece.color, mv.promoted_to().unwrap_or(piece.kind));
        let mut change = Change {
            off: [Some((piece, from)), None],
            on: [Some((after, to)), None],
        };
        if mv.is_castle() {
            let rook = Piece::new(piece.color, PieceKind::Rook);
            let (rook_from, rook_to) = if to.file() == 6 { (7, 5) } else { (0, 3) };
            change.off[1] = Some((rook, Square::from_coords(rook_from, from.rank())));
            change.on[1] = Some((rook, Square::from_coords(rook_to, from.rank())));
        } else if mv.is_capture() {
            // En passant takes a pawn that isn't on the target square.
            let square = if mv.is_en_passant() {
                Square::from_coords(to.file(), from.rank())
            } else {
                to
            };
            change.off[1] = Some((board.piece_on(square).unwrap(), square));
        }
        change
    }
}

/// The two accumulators of one position: White's view and Black's.
#[derive(Clone)]
struct Accumulator {
    sums: [Row; 2],
    /// Whether each of the `sums` is right already, or still to be done.
    ready: [bool; 2],
    views: [View; 2],
    /// How the position came from the one before it.
    change: Change,
    /// The sums of the attack inputs, kept apart.
    threat_sums: [Row; 2],
    attacks: Attacks,
    /// Whether the `attacks` and their sums are right already.
    noted: bool,
    /// Whether the `attacks` at least know where the pieces stand.
    placed: bool,
}

/// The last position added up with one view, to start from when a king
/// move brings that view back.
#[derive(Clone)]
struct Remembered {
    sums: Row,
    /// Where the pieces stood: by color, then kind.
    pieces: [[Bitboard; 6]; 2],
}

/// The accumulators of the line being searched, one per ply.
///
/// Each position is stored under its own ply, so trying the next move at
/// a ply simply overwrites the last one. Nothing has to be undone.
pub struct Accumulators {
    line: Vec<Accumulator>,
    /// For each side and each of its views.
    remembered: [Vec<Remembered>; 2],
}

impl Accumulators {
    pub fn new(root: &Board) -> Accumulators {
        let empty = Remembered {
            sums: NETWORK.bias.clone(),
            pieces: [[Bitboard::EMPTY; 6]; 2],
        };
        let mut attacks = Attacks::EMPTY;
        attacks.place(root);
        attacks.follow(&Attacks::EMPTY, &mut List::new(), &mut List::new());
        let list = attacks.list();
        Accumulators {
            line: vec![Accumulator {
                threat_sums: View::of(root).map(|view| threats_from_nothing(&list, view)),
                attacks,
                noted: true,
                placed: true,
                sums: add_up(root),
                ready: [true; 2],
                views: View::of(root),
                change: Change::default(),
            }],
            remembered: [vec![empty.clone(); VIEWS], vec![empty; VIEWS]],
        }
    }

    /// Notes that `mv` was played on `board`, the position at `ply`.
    pub fn make_move(&mut self, ply: i32, board: &Board, mv: Move) {
        let here = &mut self.line[ply as usize];
        if !here.placed {
            here.attacks.place(board);
            here.placed = true;
        }
        let change = Change::new(board, mv);
        let mut views = self.line[ply as usize].views;
        if let Some((piece, to)) = change.on[0]
            && piece.kind == PieceKind::King
        {
            views[piece.color.index()] = View::new(piece.color, to);
        }
        self.put(ply + 1, change, views);
    }

    /// The same for passing, which moves no piece.
    pub fn pass(&mut self, ply: i32) {
        let views = self.line[ply as usize].views;
        self.put(ply + 1, Change::default(), views);
    }

    fn put(&mut self, ply: i32, change: Change, views: [View; 2]) {
        let ply = ply as usize;
        if ply == self.line.len() {
            self.line.push(self.line[ply - 1].clone());
        }
        let new = &mut self.line[ply];
        new.change = change;
        new.views = views;
        new.ready = [false; 2];
        new.noted = false;
        new.placed = false;
    }

    /// The network's score of `board`, the position at `ply`, from the
    /// side to move's point of view.
    pub fn evaluate(&mut self, ply: i32, board: &Board) -> i32 {
        let bucket = bucket(board);
        self.update_threats(ply as usize, board);
        let total = Color::ALL.map(|side| {
            let weights = weights(bucket, side, board);
            self.bring_up_to_date(ply as usize, side, board, weights)
        });
        let here = &self.line[ply as usize];
        score(
            total,
            bucket,
            small(&here.sums, &here.threat_sums, board, bucket),
        )
    }

    /// Makes the attack sums right at `ply`, from the last position that
    /// has them. A side that saw it the other way round starts again.
    fn update_threats(&mut self, ply: usize, board: &Board) {
        if self.line[ply].noted {
            return;
        }
        if !self.line[ply].placed {
            self.line[ply].attacks.place(board);
            self.line[ply].placed = true;
        }
        let last = (0..ply).rev().find(|&i| self.line[i].noted).unwrap();
        let above = &self.line[ply - 1];
        if last < ply - 1 && above.placed {
            self.step(last, ply - 1);
            return self.step(ply - 1, ply);
        }
        self.step(last, ply);
    }

    fn step(&mut self, last: usize, ply: usize) {
        let (before, after) = self.line.split_at_mut(ply);
        let (old, new) = (&before[last], &mut after[0]);
        let (mut on, mut off) = (List::new(), List::new());
        new.attacks.follow(&old.attacks, &mut on, &mut off);
        new.noted = true;
        // Asking for the rows of both sides first gives them time to come
        // out of the slower memory.
        let mut rows = [const { [const { ThreatRows::new() }; 2] }; 2];
        let same = [0, 1].map(|s| old.views[s].swapped == new.views[s].swapped);
        for s in 0..2 {
            if same[s] {
                rows[s][0].fill(&on, new.views[s]);
                rows[s][1].fill(&off, new.views[s]);
            }
        }
        for s in 0..2 {
            let view = new.views[s];
            if same[s] {
                let [on_rows, off_rows] = &rows[s];
                let sums = &mut new.threat_sums[s];
                add_threats(&old.threat_sums[s], sums, on_rows, off_rows);
            } else {
                new.threat_sums[s] = threats_from_nothing(&new.attacks.list(), view);
            }
        }
    }

    /// Makes the sums of one side right at `ply`, and returns their
    /// weighted sum.
    fn bring_up_to_date(&mut self, ply: usize, side: Color, board: &Board, weights: &Row) -> i32 {
        let s = side.index();
        let view = self.line[ply].views[s];
        let mut last = ply;
        while !self.line[last].ready[s] {
            // Sums made with other rows are of no use.
            if self.line[last - 1].views[s] != view {
                return self.start_again(ply, view, board, weights);
            }
            last -= 1;
        }
        if last == ply {
            return weighted(
                &self.line[ply].sums[s],
                &self.line[ply].threat_sums[s],
                weights,
            );
        }
        for i in last + 1..ply {
            let (before, after) = self.last_step(i, s);
            update(&before.sums[s], &mut after.sums[s], view, &after.change);
        }
        // The last step gives the weighted sum along the way.
        let (before, after) = self.last_step(ply, s);
        let change = &after.change;
        let threats = &after.threat_sums[s];
        update_and_sum(
            &before.sums[s],
            &mut after.sums[s],
            view,
            change,
            threats,
            weights,
        )
    }

    /// The accumulators before and after the move that led to `ply`. The
    /// caller brings side `s` of the second one up to date.
    fn last_step(&mut self, ply: usize, s: usize) -> (&Accumulator, &mut Accumulator) {
        let (before, after) = self.line.split_at_mut(ply);
        after[0].ready[s] = true;
        (&before[ply - 1], &mut after[0])
    }

    /// Works out the sums at `ply` from the last position with this view,
    /// by the pieces that are different now.
    fn start_again(&mut self, ply: usize, view: View, board: &Board, weights: &Row) -> i32 {
        let s = view.side.index();
        let old = &mut self.remembered[s][view.index()];
        let mut off = Rows::new();
        let mut on = Rows::new();
        for color in Color::ALL {
            for kind in PieceKind::ALL {
                let before = &mut old.pieces[color.index()][kind.index()];
                let now = board.pieces(color, kind);
                let row = |square| NETWORK.row(view, (Piece::new(color, kind), square));
                for square in *before & !now {
                    off.push(row(square));
                }
                for square in now & !*before {
                    on.push(row(square));
                }
                *before = now;
            }
        }
        let new = &mut self.line[ply];
        new.ready[s] = true;
        switch_many_and_sum(
            &mut old.sums,
            &mut new.sums[s],
            &off,
            &on,
            &new.threat_sums[s],
            weights,
        )
    }
}

/// A list of rows. There are at most 32 pieces, so never more than that.
struct Rows {
    rows: [&'static Row; 32],
    len: usize,
}

impl Rows {
    fn new() -> Rows {
        Rows {
            rows: [&NETWORK.bias; 32],
            len: 0,
        }
    }

    fn push(&mut self, row: &'static Row) {
        self.rows[self.len] = row;
        self.len += 1;
    }

    fn all(&self) -> &[&'static Row] {
        &self.rows[..self.len]
    }
}

/// Changes `sums` by any number of rows, copies the result to `copy` and
/// returns its weighted sum.
fn switch_many_and_sum(
    sums: &mut Row,
    copy: &mut Row,
    off: &Rows,
    on: &Rows,
    threats: &Row,
    weights: &Row,
) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if NETWORK.avx2 {
        // Safe for the same reason as in `update`.
        return unsafe {
            switch_many_and_sum_avx2(sums, copy, off.all(), on.all(), threats, weights)
        };
    }
    for row in off.all() {
        add_row_plain(sums, row, -1);
    }
    for row in on.all() {
        add_row_plain(sums, row, 1);
    }
    copy.0 = sums.0;
    weighted_sum(copy, threats, weights)
}

/// Goes through the sums in blocks that fit in the processor's registers.
/// Each block is read once, changed by all the rows, and written once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn switch_many_and_sum_avx2(
    sums: &mut Row,
    copy: &mut Row,
    off: &[&Row],
    on: &[&Row],
    threats: &Row,
    weights: &Row,
) -> i32 {
    const BLOCK: usize = 8;
    let mut totals = [_mm256_setzero_si256(); 4];
    for start in (0..HIDDEN).step_by(BLOCK * LANES) {
        let at = |i: usize| start + i * LANES;
        let mut block = [_mm256_setzero_si256(); BLOCK];
        for (i, sum) in block.iter_mut().enumerate() {
            *sum = unsafe { load(sums, at(i)) };
        }
        for row in off {
            for (i, sum) in block.iter_mut().enumerate() {
                *sum = _mm256_sub_epi16(*sum, unsafe { load(row, at(i)) });
            }
        }
        for row in on {
            for (i, sum) in block.iter_mut().enumerate() {
                *sum = _mm256_add_epi16(*sum, unsafe { load(row, at(i)) });
            }
        }
        for (i, &sum) in block.iter().enumerate() {
            unsafe {
                _mm256_store_si256(sums.0.as_mut_ptr().add(at(i)).cast(), sum);
                _mm256_store_si256(copy.0.as_mut_ptr().add(at(i)).cast(), sum);
            }
            let total = &mut totals[i % 4];
            let sum = _mm256_add_epi16(sum, unsafe { load(threats, at(i)) });
            *total = _mm256_add_epi32(*total, product(sum, unsafe { load(weights, at(i)) }));
        }
    }
    add_lanes(totals)
}

/// The score of a single position, without a search around it.
pub fn evaluate(board: &Board) -> i32 {
    let (sums, bucket) = (add_up(board), bucket(board));
    let mut list = List::new();
    let mut attacks = Attacks::EMPTY;
    attacks.place(board);
    attacks.follow(&Attacks::EMPTY, &mut list, &mut List::new());
    let threats = View::of(board).map(|view| threats_from_nothing(&list, view));
    let total = Color::ALL.map(|side| {
        let s = side.index();
        weighted(&sums[s], &threats[s], weights(bucket, side, board))
    });
    score(total, bucket, small(&sums, &threats, board, bucket))
}

/// A few rows of attack inputs.
struct ThreatRows {
    rows: [MaybeUninit<&'static [i8; WIDTH]>; 256],
    len: usize,
}

impl ThreatRows {
    const fn new() -> ThreatRows {
        ThreatRows {
            rows: [const { MaybeUninit::uninit() }; 256],
            len: 0,
        }
    }
    #[inline]
    fn fill(&mut self, list: &List, view: View) {
        let t = &*threats::TABLES;
        let (side, turn) = (view.side.index(), view.turn());
        for (slot, &item) in self.rows.iter_mut().zip(list.all()) {
            let row = NETWORK.threat_row(threats::input(t, item, side, turn));
            #[cfg(target_arch = "x86_64")]
            prefetch(row);
            slot.write(row);
        }
        self.len = list.all().len();
    }
    fn all(&self) -> &[&'static [i8; WIDTH]] {
        // Safe because `of` has written the first `len`.
        unsafe { std::slice::from_raw_parts(self.rows.as_ptr().cast(), self.len) }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn prefetch(row: &'static [i8; WIDTH]) {
    for at in (0..WIDTH).step_by(64) {
        unsafe { _mm_prefetch::<_MM_HINT_T0>(row.as_ptr().add(at)) };
    }
}

fn threats_from_nothing(list: &List, view: View) -> Row {
    let zero = Row([0; HIDDEN]);
    let mut sums = Row([0; HIDDEN]);
    let mut on = ThreatRows::new();
    on.fill(list, view);
    add_threats(&zero, &mut sums, &on, &ThreatRows::new());
    sums
}

fn add_threats(before: &Row, after: &mut Row, on: &ThreatRows, off: &ThreatRows) {
    #[cfg(target_arch = "x86_64")]
    if NETWORK.avx2 {
        // Safe for the same reason as in `update`.
        return unsafe { add_threats_avx2(before, after, on.all(), off.all()) };
    }
    add_threats_plain(before, after, on, off);
}

fn add_threats_plain(before: &Row, after: &mut Row, on: &ThreatRows, off: &ThreatRows) {
    after.0 = before.0;
    // In every 32 columns the file has the middle two eighths swapped, for
    // the AVX2 version.
    let place = |i: usize| match i % 32 / 8 {
        1 => i + 8,
        2 => i - 8,
        _ => i,
    };
    for (rows, sign) in [(on, 1), (off, -1)] {
        for row in rows.all() {
            for i in 0..WIDTH {
                after.0[i] += row[place(i)] as i16 * sign;
            }
        }
    }
}

/// Goes through the sums in parts that fit in the registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_threats_avx2(
    before: &Row,
    after: &mut Row,
    on: &[&'static [i8; WIDTH]],
    off: &[&'static [i8; WIDTH]],
) {
    const PART: usize = 8;
    for start in (0..WIDTH).step_by(PART * LANES) {
        let mut sums = [_mm256_setzero_si256(); PART];
        for (i, sum) in sums.iter_mut().enumerate() {
            *sum = unsafe { load(before, start + i * LANES) };
        }
        // Two rows at a time: their bytes are interleaved, and one
        // instruction adds up the neighbours.
        let ones = _mm256_set1_epi8(1);
        let pair = |rows: &[&'static [i8; WIDTH]], i: usize| unsafe {
            let at = start + i * LANES;
            let a = _mm256_loadu_si256(rows[0].as_ptr().add(at).cast());
            let b = match rows.get(1) {
                Some(b) => _mm256_loadu_si256(b.as_ptr().add(at).cast()),
                None => _mm256_setzero_si256(),
            };
            [
                _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a, b)),
                _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a, b)),
            ]
        };
        for rows in on.chunks(2) {
            for i in (0..PART).step_by(2) {
                let [x, y] = pair(rows, i);
                sums[i] = _mm256_add_epi16(sums[i], x);
                sums[i + 1] = _mm256_add_epi16(sums[i + 1], y);
            }
        }
        for rows in off.chunks(2) {
            for i in (0..PART).step_by(2) {
                let [x, y] = pair(rows, i);
                sums[i] = _mm256_sub_epi16(sums[i], x);
                sums[i + 1] = _mm256_sub_epi16(sums[i + 1], y);
            }
        }
        for (i, sum) in sums.iter().enumerate() {
            unsafe { _mm256_store_si256(after.0.as_mut_ptr().add(start + i * LANES).cast(), *sum) };
        }
    }
}

/// Both accumulators from nothing.
fn add_up(board: &Board) -> [Row; 2] {
    View::of(board).map(|view| {
        let mut sums = NETWORK.bias.clone();
        for square in board.occupied() {
            let input = (board.piece_on(square).unwrap(), square);
            add_row(&mut sums, NETWORK.row(view, input), 1);
        }
        sums
    })
}

/// The rows that `change` takes away and the ones it adds.
fn rows(view: View, change: &Change) -> [[Option<&'static Row>; 2]; 2] {
    let net = &*NETWORK;
    [change.off, change.on].map(|side| side.map(|input| input.map(|input| net.row(view, input))))
}

fn update(before: &Row, after: &mut Row, view: View, change: &Change) {
    let [off, on] = rows(view, change);
    #[cfg(target_arch = "x86_64")]
    if NETWORK.avx2 {
        // Safe because the processor was asked whether it can do this.
        return unsafe { switch_rows_avx2(before, after, off, on) };
    }
    switch_rows(before, after, off, on);
}

/// Does `update` and returns the weighted sum of the result.
fn update_and_sum(
    before: &Row,
    after: &mut Row,
    view: View,
    change: &Change,
    threats: &Row,
    weights: &Row,
) -> i32 {
    let [off, on] = rows(view, change);
    #[cfg(target_arch = "x86_64")]
    if NETWORK.avx2 {
        // Safe for the same reason as in `update`.
        return unsafe { switch_and_sum_avx2(before, after, off, on, threats, weights) };
    }
    switch_rows(before, after, off, on);
    weighted_sum(after, threats, weights)
}

fn weighted(sums: &Row, threats: &Row, weights: &Row) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if NETWORK.avx2 {
        // Safe for the same reason as in `update`.
        return unsafe { weighted_sum_avx2(sums, threats, weights) };
    }
    weighted_sum(sums, threats, weights)
}

/// Adds `row` to the sums, or takes it away if `sign` is -1.
fn add_row(sums: &mut Row, row: &Row, sign: i16) {
    #[cfg(target_arch = "x86_64")]
    if NETWORK.avx2 {
        // Safe for the same reason as in `update`.
        return unsafe { add_row_avx2(sums, row, sign) };
    }
    add_row_plain(sums, row, sign);
}

fn bucket(board: &Board) -> usize {
    (board.occupied().count() as usize - 2) / 4
}

/// The second layer's weights for one of the two sides.
fn weights(bucket: usize, side: Color, board: &Board) -> &'static Row {
    &NETWORK.outputs[bucket][(side != board.side_to_move) as usize]
}

/// Four inputs of the first small layer times their weights, for all of its
/// sums. The processor multiplies and adds bytes in groups of four.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Four([[i8; 4]; SMALL_A]);

/// The small layers for one bucket.
struct Top {
    /// For every four sums, the side to move first.
    first: Vec<Four>,
    first_bias: [f32; SMALL_A],
    /// By input, then by sum.
    second: [[f32; SMALL_B]; 2 * SMALL_A],
    second_bias: [f32; SMALL_B],
    last: [f32; SMALL_B],
    last_bias: f32,
}

fn read_tops(file: &[u8]) -> Vec<Top> {
    let floats = BUCKETS * SMALL_A * 2 * HIDDEN;
    let each = SMALL_A + SMALL_B * (2 * SMALL_A + 1) + SMALL_B + 1;
    assert_eq!(file.len(), floats + 4 * BUCKETS * each);
    (0..BUCKETS)
        .map(|b| {
            let byte = |j: usize, k: usize| file[(b * SMALL_A + j) * 2 * HIDDEN + k] as i8;
            let float = |i: usize| {
                let at = floats + 4 * (b * each + i);
                f32::from_le_bytes(file[at..at + 4].try_into().unwrap())
            };
            let row = 2 * SMALL_A + 1;
            let last = SMALL_A + SMALL_B * row;
            Top {
                first: (0..HIDDEN / 2)
                    .map(|k| {
                        Four(std::array::from_fn(|j| {
                            std::array::from_fn(|i| byte(j, 4 * k + i))
                        }))
                    })
                    .collect(),
                first_bias: std::array::from_fn(float),
                second: std::array::from_fn(|i| {
                    std::array::from_fn(|j| float(SMALL_A + j * row + i))
                }),
                second_bias: std::array::from_fn(|j| float(SMALL_A + j * row + row - 1)),
                last: std::array::from_fn(|j| float(last + j)),
                last_bias: float(last + SMALL_B),
            }
        })
        .collect()
}

/// What the small layers add to the score, in units of `QA * QB`.
fn small(sums: &[Row; 2], threats: &[Row; 2], board: &Board, bucket: usize) -> i32 {
    let us = board.side_to_move.index();
    let top = &NETWORK.tops[bucket];
    #[cfg(target_arch = "x86_64")]
    if NETWORK.avx2 {
        // Safe for the same reason as in `update`.
        let value = unsafe {
            small_layers_avx2(
                [&sums[us], &sums[1 - us]],
                [&threats[us], &threats[1 - us]],
                top,
            )
        };
        return (value * (QA * QB) as f32) as i32;
    }
    (small_layers(
        [&sums[us], &sums[1 - us]],
        [&threats[us], &threats[1 - us]],
        top,
    ) * (QA * QB) as f32) as i32
}

fn small_layers(sums: [&Row; 2], threats: [&Row; 2], top: &Top) -> f32 {
    let mut out = [0i32; SMALL_A];
    for at in 0..2 * HIDDEN {
        let x = sums[at / HIDDEN].0[at % HIDDEN] + threats[at / HIDDEN].0[at % HIDDEN];
        let x = x.clamp(0, 255) as i32 >> 1;
        for (sum, w) in out.iter_mut().zip(&top.first[at / 4].0) {
            *sum += x * w[at % 4] as i32;
        }
    }
    rest(&out, top)
}

/// Everything after the first small layer. The sums are done input by
/// input, and each step rounds only once, so that every processor gets
/// exactly the same score.
fn rest(sums: &[i32; SMALL_A], top: &Top) -> f32 {
    let (mut plain, mut squares) = (top.second_bias, [0f32; SMALL_B]);
    for i in 0..SMALL_A {
        let x = sums[i] as f32 / ONE + top.first_bias[i];
        let (clipped, square) = (x.max(0.), (x * x).min(1.));
        for j in 0..SMALL_B {
            plain[j] = clipped.mul_add(top.second[i][j], plain[j]);
            squares[j] = square.mul_add(top.second[SMALL_A + i][j], squares[j]);
        }
    }
    let mut parts = [0f32; 8];
    for j in 0..SMALL_B {
        parts[j % 8] = (plain[j] + squares[j])
            .max(0.)
            .mul_add(top.last[j], parts[j % 8]);
    }
    let four: [f32; 4] = std::array::from_fn(|k| parts[k] + parts[k + 4]);
    top.last_bias + ((four[0] + four[2]) + (four[1] + four[3]))
}

/// Half of a full sum, 255 / 2, times the scale of the weights.
const ONE: f32 = 255. / 2. * 64.;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn rest_avx2(sums: [__m256i; SMALL_A / 8], top: &Top) -> f32 {
    const REGISTERS: usize = SMALL_B / 8;
    let zero = _mm256_setzero_ps();
    let mut inputs = [[0f32; 8]; 2 * SMALL_A / 8];
    for (k, sum) in sums.into_iter().enumerate() {
        let x = _mm256_div_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(ONE));
        unsafe {
            let x = _mm256_add_ps(x, _mm256_loadu_ps(top.first_bias.as_ptr().add(8 * k)));
            let square = _mm256_min_ps(_mm256_mul_ps(x, x), _mm256_set1_ps(1.));
            _mm256_storeu_ps(inputs[k].as_mut_ptr(), _mm256_max_ps(x, zero));
            _mm256_storeu_ps(inputs[k + SMALL_A / 8].as_mut_ptr(), square);
        }
    }
    let inputs = inputs.as_flattened();
    let row = |row: &[f32; SMALL_B], j: usize| unsafe { _mm256_loadu_ps(row.as_ptr().add(8 * j)) };
    // Two halves, because the processor can add to both at the same time.
    let mut plain = [zero; REGISTERS];
    let mut squares = [zero; REGISTERS];
    for (j, sum) in plain.iter_mut().enumerate() {
        *sum = row(&top.second_bias, j);
    }
    for i in 0..SMALL_A {
        let (x, square) = (
            _mm256_broadcast_ss(&inputs[i]),
            _mm256_broadcast_ss(&inputs[SMALL_A + i]),
        );
        for j in 0..REGISTERS {
            plain[j] = _mm256_fmadd_ps(x, row(&top.second[i], j), plain[j]);
            squares[j] = _mm256_fmadd_ps(square, row(&top.second[SMALL_A + i], j), squares[j]);
        }
    }
    let mut parts = zero;
    for j in 0..REGISTERS {
        let x = _mm256_max_ps(_mm256_add_ps(plain[j], squares[j]), zero);
        parts = _mm256_fmadd_ps(x, row(&top.last, j), parts);
    }
    let four = _mm_add_ps(
        _mm256_castps256_ps128(parts),
        _mm256_extractf128_ps::<1>(parts),
    );
    let two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    top.last_bias + _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps::<1>(two, two)))
}

/// Which bits are set in each number of eight bits.
#[cfg(target_arch = "x86_64")]
#[repr(align(16))]
struct Bits([[u16; 8]; 256]);

#[cfg(target_arch = "x86_64")]
static BITS: Bits = {
    let mut table = [[0; 8]; 256];
    let mut number = 0;
    while number < 256 {
        let (mut bit, mut found) = (0, 0);
        while bit < 8 {
            if number >> bit & 1 == 1 {
                table[number][found] = bit;
                found += 1;
            }
            bit += 1;
        }
        number += 1;
    }
    Bits(table)
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn small_layers_avx2(sums: [&Row; 2], threats: [&Row; 2], top: &Top) -> f32 {
    const WIDE: usize = SMALL_A / 8;
    #[repr(C, align(32))]
    struct Small([u8; 2 * HIDDEN]);
    let zero = _mm256_setzero_si256();
    let mut small = Small([0; 2 * HIDDEN]);
    // The fours that are not all zero, by their place.
    let mut places = [0u16; HIDDEN / 2 + 8];
    let mut count = 0;
    let mut next = _mm_setzero_si128();
    for side in 0..2 {
        let (row, extra) = (sums[side], threats[side]);
        for at in (0..HIDDEN).step_by(2 * LANES) {
            // Packing clips to 0..255 and leaves the quarters out of order.
            let (mut a, mut b) = unsafe { (load(row, at), load(row, at + LANES)) };
            if at < WIDTH {
                a = _mm256_add_epi16(a, unsafe { load(extra, at) });
                b = _mm256_add_epi16(b, unsafe { load(extra, at + LANES) });
            }
            let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(a, b));
            let halves = _mm256_and_si256(_mm256_srli_epi16::<1>(packed), _mm256_set1_epi8(127));
            let to = side * HIDDEN + at;
            unsafe { _mm256_store_si256(small.0.as_mut_ptr().add(to).cast(), halves) };
            let empty = _mm256_cmpeq_epi32(halves, zero);
            let some = !_mm256_movemask_ps(_mm256_castsi256_ps(empty)) as usize & 0xFF;
            // Writes eight places, of which the next step keeps the first ones.
            let list = unsafe { _mm_load_si128(BITS.0[some].as_ptr().cast()) };
            unsafe {
                _mm_storeu_si128(
                    places.as_mut_ptr().add(count).cast(),
                    _mm_add_epi16(next, list),
                )
            };
            count += some.count_ones() as usize;
            next = _mm_add_epi16(next, _mm_set1_epi16(8));
        }
    }
    let ones = _mm256_set1_epi16(1);
    let mut sums = [zero; WIDE];
    for &place in &places[..count] {
        // Safe because every place is below HIDDEN / 2.
        let (four, weights) = unsafe {
            (
                small.0.as_ptr().cast::<i32>().add(place as usize).read(),
                top.first.as_ptr().add(place as usize).cast::<__m256i>(),
            )
        };
        let four = _mm256_set1_epi32(four);
        for (i, sum) in sums.iter_mut().enumerate() {
            let pairs = _mm256_maddubs_epi16(four, unsafe { _mm256_load_si256(weights.add(i)) });
            *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, ones));
        }
    }
    unsafe { rest_avx2(sums, top) }
}

/// Turns the weighted sums of both sides into the score.
fn score(total: [i32; 2], bucket: usize, small: i32) -> i32 {
    let net = &*NETWORK;
    // Squaring brought in one QA too many.
    let total = total[0].wrapping_add(total[1]) / QA + net.output_bias[bucket] + small;
    let score = total as i64 * net.scale / (QA * QB) as i64;
    (score as i32).clamp(-MAX_SCORE, MAX_SCORE)
}

// The loops where the time goes. The compiler turns them into instructions
// that handle many numbers at once. Processors with AVX2, all but the
// oldest, do 16 at a time, but a program for every processor can't assume
// it. So there are two versions, and `Network::avx2` says which one to use.
//
// `switch_rows` and `add_row_plain` are simply compiled twice. For the
// weighted sum the compiler only finds a way to do 8 at a time, so its AVX2
// version is written out by hand. So is the one that does both in a single
// pass, which saves reading all the sums back from memory.

#[inline(always)]
fn switch_rows(before: &Row, after: &mut Row, off: [Option<&Row>; 2], on: [Option<&Row>; 2]) {
    let (before, after) = (&before.0, &mut after.0);
    match (off, on) {
        // A quiet move.
        ([Some(a), None], [Some(b), None]) => {
            for i in 0..HIDDEN {
                after[i] = before[i] - a.0[i] + b.0[i];
            }
        }
        // A capture.
        ([Some(a), Some(c)], [Some(b), None]) => {
            for i in 0..HIDDEN {
                after[i] = before[i] - a.0[i] - c.0[i] + b.0[i];
            }
        }
        // Castling.
        ([Some(a), Some(c)], [Some(b), Some(d)]) => {
            for i in 0..HIDDEN {
                after[i] = before[i] - a.0[i] - c.0[i] + b.0[i] + d.0[i];
            }
        }
        // A pass.
        _ => *after = *before,
    }
}

#[inline(always)]
fn add_row_plain(sums: &mut Row, row: &Row, sign: i16) {
    for (sum, weight) in sums.0.iter_mut().zip(&row.0) {
        *sum += weight * sign;
    }
}

/// Clips every sum to 0..QA, squares it and multiplies it by its weight.
///
/// The weights are at most 127, so a clipped sum times its weight still
/// fits in 16 bits. Doing that first and the second factor after it is
/// what makes this fast.
#[inline(always)]
fn weighted_sum(sums: &Row, threats: &Row, weights: &Row) -> i32 {
    let mut total = 0i32;
    for ((&sum, &threat), &weight) in sums.0.iter().zip(&threats.0).zip(&weights.0) {
        let clipped = (sum + threat).clamp(0, QA as i16);
        let product = clipped.wrapping_mul(weight) as i32 * clipped as i32;
        total = total.wrapping_add(product);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn switch_rows_avx2(
    before: &Row,
    after: &mut Row,
    off: [Option<&Row>; 2],
    on: [Option<&Row>; 2],
) {
    switch_rows(before, after, off, on);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_row_avx2(sums: &mut Row, row: &Row, sign: i16) {
    add_row_plain(sums, row, sign);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weighted_sum_avx2(sums: &Row, threats: &Row, weights: &Row) -> i32 {
    let mut totals = [_mm256_setzero_si256(); 4];
    for block in 0..HIDDEN / (4 * LANES) {
        for (i, total) in totals.iter_mut().enumerate() {
            let at = (4 * block + i) * LANES;
            let (sum, weight) = unsafe { (load(sums, at), load(weights, at)) };
            let sum = _mm256_add_epi16(sum, unsafe { load(threats, at) });
            *total = _mm256_add_epi32(*total, product(sum, weight));
        }
    }
    add_lanes(totals)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn switch_and_sum_avx2(
    before: &Row,
    after: &mut Row,
    off: [Option<&Row>; 2],
    on: [Option<&Row>; 2],
    threats: &Row,
    weights: &Row,
) -> i32 {
    // The same loop for each kind of move, so that none has to ask inside
    // the loop how many rows there are.
    macro_rules! switch_and_sum {
        ($($switch:ident $row:ident),*) => {{
            let mut totals = [_mm256_setzero_si256(); 4];
            for block in 0..HIDDEN / (4 * LANES) {
                for (i, total) in totals.iter_mut().enumerate() {
                    let at = (4 * block + i) * LANES;
                    let (sum, weight) = unsafe { (load(before, at), load(weights, at)) };
                    $(let sum = $switch(sum, unsafe { load($row, at) });)*
                    unsafe { _mm256_store_si256(after.0.as_mut_ptr().add(at).cast(), sum) };
                    let sum = _mm256_add_epi16(sum, unsafe { load(threats, at) });
                    *total = _mm256_add_epi32(*total, product(sum, weight));
                }
            }
            add_lanes(totals)
        }};
    }
    use {_mm256_add_epi16 as add, _mm256_sub_epi16 as sub};
    match (off, on) {
        ([Some(a), None], [Some(b), None]) => switch_and_sum!(sub a, add b),
        ([Some(a), Some(c)], [Some(b), None]) => switch_and_sum!(sub a, sub c, add b),
        ([Some(a), Some(c)], [Some(b), Some(d)]) => switch_and_sum!(sub a, sub c, add b, add d),
        _ => switch_and_sum!(),
    }
}

/// How many numbers of 16 bits an AVX2 instruction handles.
#[cfg(target_arch = "x86_64")]
const LANES: usize = 16;
#[cfg(target_arch = "x86_64")]
const _: () = assert!(HIDDEN.is_multiple_of(8 * LANES));

/// Reads `LANES` numbers. `at` has to be a multiple of that, and below
/// `HIDDEN`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load(row: &Row, at: usize) -> __m256i {
    unsafe { _mm256_load_si256(row.0.as_ptr().add(at).cast()) }
}

/// One step of `weighted_sum`. The last instruction also adds up
/// neighbours, so 8 numbers of 32 bits come out.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn product(sums: __m256i, weights: __m256i) -> __m256i {
    let clipped = _mm256_max_epi16(sums, _mm256_setzero_si256());
    let clipped = _mm256_min_epi16(clipped, _mm256_set1_epi16(QA as i16));
    _mm256_madd_epi16(_mm256_mullo_epi16(clipped, weights), clipped)
}

/// Adds up everything. There are four totals because the processor can
/// work on them at the same time, while a single one would have to wait
/// for each addition.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn add_lanes([a, b, c, d]: [__m256i; 4]) -> i32 {
    let all = _mm256_add_epi32(_mm256_add_epi32(a, b), _mm256_add_epi32(c, d));
    let four = _mm_add_epi32(
        _mm256_castsi256_si128(all),
        _mm256_extracti128_si256::<1>(all),
    );
    let two = _mm_add_epi32(four, _mm_unpackhi_epi64(four, four));
    let one = _mm_add_epi32(two, _mm_shuffle_epi32::<1>(two));
    _mm_cvtsi128_si32(one)
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::tests::color_flip;

    const FENS: [&str; 6] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        "4k3/8/3p4/2p1p3/2P1P3/3P4/3K4/8 w - - 0 1",
    ];

    /// Follows every line three plies deep, evaluating only some of the
    /// positions so that changes pile up, as they do in the search.
    fn walk(acc: &mut Accumulators, board: &Board, ply: i32, seen: &mut [u64; 5]) {
        if !board.hash().is_multiple_of(3) {
            assert_eq!(acc.evaluate(ply, board), evaluate(board), "{board:?}");
            assert!(acc.line[ply as usize].sums[0].0 == add_up(board)[0].0);
            assert!(acc.line[ply as usize].sums[1].0 == add_up(board)[1].0);
            let here = &acc.line[ply as usize];
            for view in View::of(board) {
                let all = threats_from_nothing(&here.attacks.list(), view);
                assert!(here.threat_sums[view.side.index()].0 == all.0);
            }
        }
        if ply == 3 {
            return;
        }
        for &mv in board.legal_moves().iter() {
            seen[0] += mv.is_castle() as u64;
            seen[1] += mv.is_en_passant() as u64;
            seen[2] += (mv.promoted_to().is_some() && mv.is_capture()) as u64;
            seen[3] += 1;
            if ply == 2 && !seen[3].is_multiple_of(8) {
                continue;
            }
            let mut next = board.clone();
            next.make_move(mv);
            acc.make_move(ply, board, mv);
            let ply_now = ply as usize;
            seen[4] += (acc.line[ply_now].views != acc.line[ply_now + 1].views) as u64;
            walk(acc, &next, ply + 1, seen);
        }
    }

    #[test]
    fn updating_equals_adding_up() {
        let mut seen = [0; 5];
        for fen in FENS {
            let board = Board::from_fen(fen).unwrap();
            walk(&mut Accumulators::new(&board), &board, 0, &mut seen);
        }
        assert!(seen.iter().all(|&n| n > 0), "{seen:?}");
    }

    #[test]
    fn passing_changes_only_the_side_to_move() {
        let board = Board::from_fen(FENS[1]).unwrap();
        let mut acc = Accumulators::new(&board);
        let mut next = board.clone();
        next.pass();
        acc.pass(0);
        assert_eq!(acc.evaluate(1, &next), evaluate(&next));
    }

    #[test]
    fn views_swap_left_and_right() {
        let place = |side, square| {
            let view = View::new(side, Square::parse(square).unwrap());
            (view.group, view.swapped)
        };
        let (left, right) = (place(Color::White, "b1"), place(Color::White, "g1"));
        assert_eq!((left.0, false, true), (right.0, left.1, right.1));
        assert_eq!(right, place(Color::Black, "g8"));
        // The mirror image is worth the same, as long as nobody can castle.
        let score = |fen| evaluate(&Board::from_fen(fen).unwrap());
        assert_eq!(
            score("6k1/5ppp/8/8/3N4/8/5PPP/2R3K1 w - - 0 1"),
            score("1k6/ppp5/8/8/4N3/8/PPP5/1K3R2 w - - 0 1")
        );
    }

    #[test]
    fn both_colors_are_treated_alike() {
        for fen in FENS {
            let board = Board::from_fen(fen).unwrap();
            assert_eq!(evaluate(&board), evaluate(&color_flip(&board)), "{fen}");
        }
    }

    #[test]
    fn both_versions_of_the_loops_agree() {
        let sums = Row(std::array::from_fn(|i| (i * 37 % 600) as i16 - 150));
        let weights = Row(std::array::from_fn(|i| (i * 53 % 255) as i16 - 127));
        let threats = Row(std::array::from_fn(|i| (i * 41 % 300) as i16 - 150));
        let slow: i64 = (0..HIDDEN)
            .map(|i| (sums.0[i] + threats.0[i]).clamp(0, 255) as i64)
            .zip(weights.0)
            .map(|(x, w)| x * x * w as i64)
            .sum();
        assert_eq!(weighted_sum(&sums, &threats, &weights) as i64, slow);
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            assert_eq!(
                unsafe { weighted_sum_avx2(&sums, &threats, &weights) } as i64,
                slow
            );
        }
    }

    #[test]
    fn both_versions_of_the_small_layers_agree() {
        // Only the first sums have attacks.
        let narrow = |step: usize| {
            Row(std::array::from_fn(|i| {
                if i < WIDTH {
                    (i * step % 90) as i16 - 40
                } else {
                    0
                }
            }))
        };
        let row = |step: usize| Row(std::array::from_fn(|i| (i * step % 500) as i16 - 150));
        for top in &NETWORK.tops {
            let slow = small_layers([&row(37), &row(53)], [&narrow(3), &narrow(5)], top);
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                assert_eq!(
                    unsafe {
                        small_layers_avx2([&row(37), &row(53)], [&narrow(3), &narrow(5)], top)
                    },
                    slow
                );
            }
        }
    }

    #[test]
    fn both_versions_of_the_attacks_agree() {
        let rows = |inputs: &[usize]| {
            let mut rows = ThreatRows::new();
            for &input in inputs {
                rows.rows[rows.len].write(NETWORK.threat_row(input));
                rows.len += 1;
            }
            rows
        };
        let before = Row(std::array::from_fn(|i| {
            if i < WIDTH {
                (i * 37 % 300) as i16 - 150
            } else {
                0
            }
        }));
        let (on, off) = (rows(&[5, 1_000, 30_000, 77_777]), rows(&[6, 40_000]));
        let mut plain = Row([0; HIDDEN]);
        add_threats_plain(&before, &mut plain, &on, &off);
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            let mut fast = Row([0; HIDDEN]);
            unsafe { add_threats_avx2(&before, &mut fast, on.all(), off.all()) };
            assert!(fast.0 == plain.0);
        }
    }

    #[test]
    fn one_pass_equals_two() {
        let row = |step: usize| Row(std::array::from_fn(|i| (i * step % 401) as i16 - 200));
        let (before, weights) = (row(37), Row(row(53).0.map(|w| w.clamp(-127, 127))));
        let (a, b, c, d) = (&row(11), &row(17), &row(23), &row(29));
        for (off, on) in [
            ([None, None], [None, None]),
            ([Some(a), None], [Some(b), None]),
            ([Some(a), Some(c)], [Some(b), None]),
            ([Some(a), Some(c)], [Some(b), Some(d)]),
        ] {
            let mut two = row(1);
            switch_rows(&before, &mut two, off, on);
            let total = weighted_sum(&two, &row(31), &weights);
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                let mut one = row(1);
                let sum =
                    unsafe { switch_and_sum_avx2(&before, &mut one, off, on, &row(31), &weights) };
                assert!(one.0 == two.0);
                assert_eq!(sum, total);
            }
        }
    }

    #[test]
    fn many_rows_at_once_equal_one_by_one() {
        // `update` and `start_again` both have to end up at `add_up`, which
        // `walk` checks for this processor. This is the other version.
        let net = &*NETWORK;
        let (mut off, mut on) = (Rows::new(), Rows::new());
        for i in 0..3 {
            off.push(&net.inputs[i * 100]);
            on.push(&net.inputs[i * 100 + 50]);
        }
        on.push(&net.inputs[700]);
        let weights = &net.outputs[3][0];
        let mut plain = net.bias.clone();
        for row in off.all() {
            add_row_plain(&mut plain, row, -1);
        }
        for row in on.all() {
            add_row_plain(&mut plain, row, 1);
        }
        let (mut sums, mut copy) = (net.bias.clone(), net.bias.clone());
        let total =
            switch_many_and_sum(&mut sums, &mut copy, &off, &on, &Row([3; HIDDEN]), weights);
        assert!(sums.0 == plain.0 && copy.0 == plain.0);
        assert_eq!(total, weighted_sum(&plain, &Row([3; HIDDEN]), weights));
    }

    #[test]
    fn knows_who_is_winning() {
        let queen_up = Board::from_fen("4k3/pppp4/8/8/8/8/PPPP4/3QK3 w - - 0 1").unwrap();
        assert!(evaluate(&queen_up) > 400);
        let queen_down = Board::from_fen("4k3/pppp4/8/8/8/8/PPPP4/3QK3 b - - 0 1").unwrap();
        assert!(evaluate(&queen_down) < -400);
    }
}
