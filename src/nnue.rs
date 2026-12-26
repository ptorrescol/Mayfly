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
//! The trick that makes it fast: a move only switches two to four inputs.
//! So instead of adding up all the rows again, the accumulator is copied
//! from the position before the move and changed by those few rows. That
//! waits until the position really needs an evaluation, because many are
//! cut off without one.
//!
//! All the arithmetic is in whole numbers. The first layer is scaled by
//! `QA` and the second by `QB`.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::LazyLock;

use crate::board::Board;
use crate::moves::Move;
use crate::types::{Color, Piece, PieceKind, Square};

/// The trained network. "MAYFLYN1", the number of hidden sums, the scale,
/// 16 unused bytes, then the weights.
static FILE: &[u8] = include_bytes!("network.bin");
const FILE_LEN: usize = include_bytes!("network.bin").len();
const HEADER: usize = 32;

const INPUTS: usize = 768;
/// The second layer comes in eight versions, chosen by how many pieces are
/// left: an endgame needs other weights than an opening.
const BUCKETS: usize = 8;
/// How many sums each accumulator has. It follows from the file's size, so
/// another network only needs another file.
const HIDDEN: usize = (FILE_LEN - HEADER - 4 * BUCKETS) / 2 / (INPUTS + 1 + 2 * BUCKETS);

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
    inputs: Vec<Row>,
    /// What the sums start from.
    bias: Row,
    /// For each bucket, the side to move and then the opponent.
    outputs: Vec<[Row; 2]>,
    output_bias: [i32; BUCKETS],
    scale: i64,
    avx2: bool,
}

static NETWORK: LazyLock<Network> = LazyLock::new(|| Network::read(FILE));

/// Reads the network now. Otherwise the first move of the first game
/// would have to wait for it.
pub fn prepare() {
    LazyLock::force(&NETWORK);
}

impl Network {
    fn read(file: &[u8]) -> Network {
        let word = |at: usize| i32::from_le_bytes(file[at..at + 4].try_into().unwrap());
        assert!(file.starts_with(b"MAYFLYN1") && word(8) == HIDDEN as i32);
        let row = |index: usize| {
            let start = HEADER + 2 * HIDDEN * index;
            Row(std::array::from_fn(|i| {
                i16::from_le_bytes([file[start + 2 * i], file[start + 2 * i + 1]])
            }))
        };
        Network {
            inputs: (0..INPUTS).map(row).collect(),
            bias: row(INPUTS),
            outputs: (0..BUCKETS)
                .map(|b| [row(INPUTS + 1 + 2 * b), row(INPUTS + 2 + 2 * b)])
                .collect(),
            output_bias: std::array::from_fn(|b| word(FILE_LEN - 4 * (BUCKETS - b))),
            scale: word(12) as i64,
            avx2: has_avx2(),
        }
    }

    fn row(&self, view: Color, (piece, square): (Piece, Square)) -> &Row {
        let (color, square) = match view {
            Color::White => (piece.color, square.index()),
            Color::Black => (piece.color.flip(), square.index() ^ 56),
        };
        &self.inputs[(color.index() * 6 + piece.kind.index()) * 64 + square]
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
    /// How the position came from the one before it.
    change: Change,
    /// Whether `sums` is right already, or `change` is still to be done.
    ready: bool,
}

/// The accumulators of the line being searched, one per ply.
///
/// Each position is stored under its own ply, so trying the next move at
/// a ply simply overwrites the last one. Nothing has to be undone.
pub struct Accumulators(Vec<Accumulator>);

impl Accumulators {
    pub fn new(root: &Board) -> Accumulators {
        Accumulators(vec![Accumulator {
            sums: add_up(root),
            change: Change::default(),
            ready: true,
        }])
    }

    /// Notes that `mv` was played on `board`, the position at `ply`.
    pub fn make_move(&mut self, ply: i32, board: &Board, mv: Move) {
        self.put(ply + 1, Change::new(board, mv));
    }

    /// The same for passing, which moves no piece.
    pub fn pass(&mut self, ply: i32) {
        self.put(ply + 1, Change::default());
    }

    fn put(&mut self, ply: i32, change: Change) {
        let ply = ply as usize;
        if ply == self.0.len() {
            self.0.push(self.0[ply - 1].clone());
        }
        self.0[ply].change = change;
        self.0[ply].ready = false;
    }

    /// The network's score of `board`, the position at `ply`, from the
    /// side to move's point of view.
    pub fn evaluate(&mut self, ply: i32, board: &Board) -> i32 {
        let ply = ply as usize;
        let mut last = ply;
        while !self.0[last].ready {
            last -= 1;
        }
        if last == ply {
            return output(&self.0[ply].sums, board);
        }
        for i in last + 1..ply {
            let (before, after) = self.last_step(i);
            for view in Color::ALL {
                let v = view.index();
                update(&before.sums[v], &mut after.sums[v], view, &after.change);
            }
        }
        // The last step gives the score along the way.
        let (before, after) = self.last_step(ply);
        let bucket = bucket(board);
        let total = Color::ALL.map(|view| {
            let v = view.index();
            let weights = weights(bucket, view, board);
            update_and_sum(
                &before.sums[v],
                &mut after.sums[v],
                view,
                &after.change,
                weights,
            )
        });
        score(total, bucket)
    }

    /// The accumulators before and after the move that led to `ply`. The
    /// caller brings the second one up to date.
    fn last_step(&mut self, ply: usize) -> (&Accumulator, &mut Accumulator) {
        let (before, after) = self.0.split_at_mut(ply);
        after[0].ready = true;
        (&before[ply - 1], &mut after[0])
    }
}

/// The score of a single position, without a search around it.
pub fn evaluate(board: &Board) -> i32 {
    output(&add_up(board), board)
}

/// Both accumulators from nothing.
fn add_up(board: &Board) -> [Row; 2] {
    let net = &*NETWORK;
    Color::ALL.map(|view| {
        let mut sums = net.bias.clone();
        for square in board.occupied() {
            let input = (board.piece_on(square).unwrap(), square);
            for (sum, weight) in sums.0.iter_mut().zip(&net.row(view, input).0) {
                *sum += weight;
            }
        }
        sums
    })
}

/// The rows that `change` takes away and the ones it adds.
fn rows(view: Color, change: &Change) -> [[Option<&'static Row>; 2]; 2] {
    let net = &*NETWORK;
    [change.off, change.on].map(|side| side.map(|input| input.map(|input| net.row(view, input))))
}

fn update(before: &Row, after: &mut Row, view: Color, change: &Change) {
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
    view: Color,
    change: &Change,
    weights: &Row,
) -> i32 {
    let [off, on] = rows(view, change);
    #[cfg(target_arch = "x86_64")]
    if NETWORK.avx2 {
        // Safe for the same reason as in `update`.
        return unsafe { switch_and_sum_avx2(before, after, off, on, weights) };
    }
    switch_rows(before, after, off, on);
    weighted_sum(after, weights)
}

fn output(sums: &[Row; 2], board: &Board) -> i32 {
    let bucket = bucket(board);
    let total = Color::ALL.map(|view| {
        let (sums, weights) = (&sums[view.index()], weights(bucket, view, board));
        #[cfg(target_arch = "x86_64")]
        if NETWORK.avx2 {
            // Safe for the same reason as in `update`.
            return unsafe { weighted_sum_avx2(sums, weights) };
        }
        weighted_sum(sums, weights)
    });
    score(total, bucket)
}

fn bucket(board: &Board) -> usize {
    (board.occupied().count() as usize - 2) / 4
}

/// The second layer's weights for one of the two views.
fn weights(bucket: usize, view: Color, board: &Board) -> &'static Row {
    &NETWORK.outputs[bucket][(view != board.side_to_move) as usize]
}

/// Turns the weighted sums of both views into the score.
fn score(total: [i32; 2], bucket: usize) -> i32 {
    let net = &*NETWORK;
    // Squaring brought in one QA too many.
    let total = total[0].wrapping_add(total[1]) / QA + net.output_bias[bucket];
    let score = total as i64 * net.scale / (QA * QB) as i64;
    (score as i32).clamp(-MAX_SCORE, MAX_SCORE)
}

// The loops where the time goes. The compiler turns them into instructions
// that handle many numbers at once. Processors with AVX2, all but the
// oldest, do 16 at a time, but a program for every processor can't assume
// it. So there are two versions, and `Network::avx2` says which one to use.
//
// `switch_rows` is simply compiled twice. For the weighted sum the compiler
// only finds a way to do 8 at a time, so its AVX2 version is written out by
// hand. So is the one that does both in a single pass, which saves reading
// all the sums back from memory.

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

/// Clips every sum to 0..QA, squares it and multiplies it by its weight.
///
/// The weights are at most 127, so a clipped sum times its weight still
/// fits in 16 bits. Doing that first and the second factor after it is
/// what makes this fast.
#[inline(always)]
fn weighted_sum(sums: &Row, weights: &Row) -> i32 {
    let mut total = 0i32;
    for (&sum, &weight) in sums.0.iter().zip(&weights.0) {
        let clipped = sum.clamp(0, QA as i16);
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
unsafe fn weighted_sum_avx2(sums: &Row, weights: &Row) -> i32 {
    let mut totals = [_mm256_setzero_si256(); 4];
    for at in (0..HIDDEN).step_by(LANES) {
        let (sum, weight) = unsafe { (load(sums, at), load(weights, at)) };
        let total = &mut totals[at / LANES % 4];
        *total = _mm256_add_epi32(*total, product(sum, weight));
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
    weights: &Row,
) -> i32 {
    // The same loop for each kind of move, so that none has to ask inside
    // the loop how many rows there are.
    macro_rules! switch_and_sum {
        ($($switch:ident $row:ident),*) => {{
            let mut totals = [_mm256_setzero_si256(); 4];
            for at in (0..HIDDEN).step_by(LANES) {
                let (sum, weight) = unsafe { (load(before, at), load(weights, at)) };
                $(let sum = $switch(sum, unsafe { load($row, at) });)*
                unsafe { _mm256_store_si256(after.0.as_mut_ptr().add(at).cast(), sum) };
                let total = &mut totals[at / LANES % 4];
                *total = _mm256_add_epi32(*total, product(sum, weight));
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
const _: () = assert!(HIDDEN.is_multiple_of(4 * LANES));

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

fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    return false;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::tests::color_flip;

    const FENS: [&str; 5] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    ];

    /// Follows every line three plies deep, evaluating only some of the
    /// positions so that changes pile up, as they do in the search.
    fn walk(acc: &mut Accumulators, board: &Board, ply: i32, seen: &mut [u64; 4]) {
        if !board.hash().is_multiple_of(3) {
            assert_eq!(acc.evaluate(ply, board), evaluate(board), "{board:?}");
            assert!(acc.0[ply as usize].sums[0].0 == add_up(board)[0].0);
            assert!(acc.0[ply as usize].sums[1].0 == add_up(board)[1].0);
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
            walk(acc, &next, ply + 1, seen);
        }
    }

    #[test]
    fn updating_equals_adding_up() {
        let mut seen = [0; 4];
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
        let slow: i64 = (0..HIDDEN)
            .map(|i| sums.0[i].clamp(0, 255) as i64)
            .zip(weights.0)
            .map(|(x, w)| x * x * w as i64)
            .sum();
        assert_eq!(weighted_sum(&sums, &weights) as i64, slow);
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            assert_eq!(unsafe { weighted_sum_avx2(&sums, &weights) } as i64, slow);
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
            let total = weighted_sum(&two, &weights);
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                let mut one = row(1);
                let sum = unsafe { switch_and_sum_avx2(&before, &mut one, off, on, &weights) };
                assert!(one.0 == two.0);
                assert_eq!(sum, total);
            }
        }
    }

    #[test]
    fn knows_who_is_winning() {
        let queen_up = Board::from_fen("4k3/pppp4/8/8/8/8/PPPP4/3QK3 w - - 0 1").unwrap();
        assert!(evaluate(&queen_up) > 400);
        let queen_down = Board::from_fen("4k3/pppp4/8/8/8/8/PPPP4/3QK3 b - - 0 1").unwrap();
        assert!(evaluate(&queen_down) < -400);
    }
}
