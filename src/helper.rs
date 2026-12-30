//! A second, very small network that only looks at which pieces are
//! attacked and defended. Its result is added to the big one's.
//!
//! It has one input for each piece, square and state. The state says how
//! the piece is attacked: not, once, more often, or by something cheaper;
//! and how it is defended: not, once, more often, or by a pawn.
//!
//! White's view and Black's are kept side by side, and so are their rows of
//! weights. Then everything can be done for both at once.
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

use crate::attacks::*;
use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::processor::{Level, level};
use crate::types::{Color, PieceKind};

const FILE_SIZE: usize = include_bytes!("helper.bin").len();
#[repr(C, align(64))]
struct File([u8; FILE_SIZE]);
static FILE: File = File(*include_bytes!("helper.bin"));
const BUCKETS: usize = 8;
const ROWS: usize = 256 * 64;
/// How many sums each side has. The file: for each input a row of bytes for
/// both sides, then in two bytes what the sums start from (both sides), 16
/// rows of output weights (one side), then the output biases.
const SIZE: usize = (FILE_SIZE - 4 * BUCKETS) / (2 * ROWS + 2 * (2 + 2 * BUCKETS));
const BOTH: usize = 2 * SIZE;
const QA: i32 = 255;

type Bytes = [i8; BOTH];
#[derive(Clone)]
#[repr(C, align(64))]
struct Row<const N: usize>([i16; N]);

fn start() -> &'static Row<BOTH> {
    unsafe { &*FILE.0.as_ptr().add(ROWS * BOTH).cast() }
}
#[inline]
fn weights(index: usize) -> &'static Row<SIZE> {
    assert!(index < 2 * BUCKETS);
    unsafe {
        &*FILE
            .0
            .as_ptr()
            .add(ROWS * BOTH + 2 * BOTH + index * 2 * SIZE)
            .cast()
    }
}
pub fn bias(bucket: usize) -> i32 {
    let at = FILE_SIZE - 4 * BUCKETS + 4 * bucket;
    i32::from_le_bytes([FILE.0[at], FILE.0[at + 1], FILE.0[at + 2], FILE.0[at + 3]])
}

/// Eight bits for every square, one bitboard for each: two for how the
/// piece there is defended, two for how it is attacked, three for its kind
/// (1 to 6, 0 for an empty square) and one if it is black.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Planes([u64; 8]);

impl Planes {
    #[inline]
    fn place(&mut self, board: &Board) {
        let k = |kind| board.kind(kind).0;
        use PieceKind::*;
        let (q, b, king) = (k(Queen), k(Bishop), k(King));
        self.0[4] = k(Pawn) | b | q;
        self.0[5] = k(Knight) | b | king;
        self.0[6] = k(Rook) | q | king;
        self.0[7] = board.color(Color::Black).0;
    }

    /// Finds out what is attacked.
    fn look(&mut self) {
        let [_, _, _, _, x, y, z, black] = self.0;
        let all = x | y | z;
        let white = all & !black;
        let kinds = [x & !y & !z, y & !x & !z, x & y, z & !x & !y, x & z, y & z];
        let w = Reach::new(&kinds, white, all, true);
        let b = Reach::new(&kinds, black, all, false);
        let some = all & !kinds[5];
        let by = |x: u64, y: u64| (white & x) | (black & y);
        let cheaper = (by(b.pawns, w.pawns) & (kinds[0] | kinds[1] | kinds[2]))
            | (by(b.minors, w.minors) & kinds[3])
            | (by(b.rooks, w.rooks) & kinds[4]);
        let (attacked, attacked_twice) = (some & by(b.all, w.all), some & by(b.twice, w.twice));
        let (defended, defended_twice) = (some & by(w.all, b.all), some & by(w.twice, b.twice));
        let by_pawn = some & by(w.pawns, b.pawns);
        self.0[0] = by_pawn | (defended & !defended_twice);
        self.0[1] = by_pawn | defended_twice;
        self.0[2] = cheaper | (attacked & !attacked_twice);
        self.0[3] = cheaper | attacked_twice;
    }

    #[inline]
    fn occupied(&self) -> u64 {
        self.0[4] | self.0[5] | self.0[6]
    }

    #[inline]
    fn code(&self, square: u32) -> usize {
        #[cfg(target_feature = "avx2")]
        unsafe {
            let up = _mm256_set1_epi64x(63 - square as i64);
            let half = |i: usize| {
                let x = _mm256_sllv_epi64(_mm256_load_si256(self.0.as_ptr().add(i).cast()), up);
                _mm256_movemask_pd(_mm256_castsi256_pd(x)) as usize
            };
            half(0) | half(4) << 4
        }
        #[cfg(not(target_feature = "avx2"))]
        (0..8).fold(0, |c, i| c | ((self.0[i] >> square & 1) as usize) << i)
    }
}

/// What one side attacks.
struct Reach {
    pawns: u64,
    minors: u64,
    rooks: u64,
    all: u64,
    twice: u64,
}

impl Reach {
    #[inline]
    fn new(kinds: &[u64; 6], own: u64, all: u64, white: bool) -> Reach {
        let pawns = kinds[0] & own;
        let (left, right) = (pawns & !Bitboard::FILE_A.0, pawns & !Bitboard::FILE_H.0);
        let (l, r) = if white {
            (left << 7, right << 9)
        } else {
            (left >> 9, right >> 7)
        };
        let (mut a, mut twice) = (l | r, l & r);
        let pawns = a;
        let mut add = |x: Bitboard| {
            twice |= a & x.0;
            a |= x.0;
            a
        };
        let of = |k: usize| Bitboard(kinds[k] & own);
        let all = Bitboard(all);
        let mut minors = pawns;
        for from in of(1) {
            minors = add(knight_attacks(from));
        }
        for from in of(2) {
            minors = add(bishop_attacks(from, all));
        }
        let mut rooks = minors;
        for from in of(3) {
            rooks = add(rook_attacks(from, all));
        }
        for from in of(4) {
            add(queen_attacks(from, all));
        }
        for from in of(5) {
            add(king_attacks(from));
        }
        Reach {
            pawns,
            minors,
            rooks,
            all: a,
            twice,
        }
    }
}

struct Few<T, const N: usize> {
    items: [MaybeUninit<T>; N],
    len: usize,
}
impl<T, const N: usize> Few<T, N> {
    const fn new() -> Self {
        Few {
            items: [const { MaybeUninit::uninit() }; N],
            len: 0,
        }
    }
    #[inline]
    fn push(&mut self, x: T) {
        self.items[self.len].write(x);
        self.len += 1;
    }
    #[inline]
    fn all(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.items.as_ptr().cast(), self.len) }
    }
}

#[derive(Clone)]
struct Place {
    sums: Row<BOTH>,
    planes: Planes,
    placed: bool,
    ready: bool,
}

pub struct Helper {
    line: Vec<Place>,
}

impl Helper {
    pub fn new(root: &Board) -> Helper {
        let mut new = Place {
            sums: Row([0; BOTH]),
            planes: Planes([0; 8]),
            placed: true,
            ready: true,
        };
        new.planes.place(root);
        new.planes.look();
        let mut on = Few::new();
        rows(&new.planes, new.planes.occupied(), &mut on);
        change(start(), &mut new.sums, &[], on.all());
        Helper { line: vec![new] }
    }

    /// Notes that a move was made at `ply`. `board` is the position before.
    #[inline]
    pub fn make_move(&mut self, ply: usize, board: Option<&Board>) {
        let here = &mut self.line[ply];
        if let Some(board) = board
            && !here.placed
        {
            here.planes.place(board);
            here.placed = true;
        }
        if ply + 1 == self.line.len() {
            let copy = self.line[ply].clone();
            self.line.push(copy);
        }
        let new = &mut self.line[ply + 1];
        new.placed = false;
        new.ready = false;
    }

    /// The weighted sum for the position at `ply`.
    #[inline(never)]
    pub fn evaluate(&mut self, ply: usize, board: &Board, bucket: usize) -> i32 {
        let here = &mut self.line[ply];
        if !here.placed {
            here.planes.place(board);
            here.placed = true;
        }
        if !here.ready {
            if !self.line[ply - 1].ready && self.line[ply - 1].placed {
                self.bring(ply - 1);
            }
            self.bring(ply);
        }
        let black = board.side_to_move.index();
        weighted(
            &self.line[ply].sums,
            [weights(2 * bucket + black), weights(2 * bucket + 1 - black)],
        )
    }

    fn bring(&mut self, ply: usize) {
        let (before, after) = self.line.split_at_mut(ply);
        let old = before.iter().rev().find(|p| p.ready).unwrap();
        let new = &mut after[0];
        new.ready = true;
        new.planes.look();
        let changed = (0..8).fold(0, |c, i| c | (old.planes.0[i] ^ new.planes.0[i]));
        let (mut off, mut on) = (Few::new(), Few::new());
        rows(&new.planes, changed & new.planes.occupied(), &mut on);
        rows(&old.planes, changed & old.planes.occupied(), &mut off);
        change(&old.sums, &mut new.sums, off.all(), on.all());
    }
}

#[inline]
fn rows(planes: &Planes, mut squares: u64, rows: &mut Few<&'static Bytes, 32>) {
    while squares != 0 {
        let square = squares.trailing_zeros();
        squares &= squares - 1;
        let input = (planes.code(square) & 255) * 64 + square as usize;
        let at = unsafe { FILE.0.as_ptr().add(input * BOTH) };
        #[cfg(target_arch = "x86_64")]
        for i in (0..BOTH).step_by(64) {
            unsafe { _mm_prefetch::<_MM_HINT_T0>(at.add(i).cast()) }
        }
        rows.push(unsafe { &*at.cast() });
    }
}

/// The score of a single position.
pub fn evaluate(board: &Board, bucket: usize) -> i32 {
    Helper::new(board).evaluate(0, board, bucket)
}

fn change(before: &Row<BOTH>, after: &mut Row<BOTH>, off: &[&Bytes], on: &[&Bytes]) {
    #[cfg(target_arch = "x86_64")]
    if level() >= Level::Avx2 {
        return unsafe { change_avx2(before, after, off, on) };
    }
    // The file has the middle two eighths of every 32 columns swapped.
    let place = |i: usize| match i / 8 % 4 {
        1 => i + 8,
        2 => i - 8,
        _ => i,
    };
    for i in 0..BOTH {
        let sum = |rows: &[&Bytes]| rows.iter().map(|r| r[place(i)] as i16).sum::<i16>();
        after.0[i] = before.0[i] - sum(off) + sum(on);
    }
}

fn weighted(sums: &Row<BOTH>, weights: [&Row<SIZE>; 2]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if level() >= Level::Avx2 {
        return unsafe { weighted_avx2(sums, weights) };
    }
    let all = weights[0].0.iter().chain(&weights[1].0);
    sums.0.iter().zip(all).fold(0i32, |t, (&s, &w)| {
        let c = s.clamp(0, QA as i16) as i32;
        t.wrapping_add(c * w as i32 * c)
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn change_avx2(before: &Row<BOTH>, after: &mut Row<BOTH>, off: &[&Bytes], on: &[&Bytes]) {
    const BLOCK: usize = 8;
    let ones = _mm256_set1_epi8(1);
    for start in (0..BOTH).step_by(BLOCK * 16) {
        let mut block: [__m256i; BLOCK] = std::array::from_fn(|i| unsafe {
            _mm256_load_si256(before.0.as_ptr().add(start + 16 * i).cast())
        });
        macro_rules! bytes {
            ($rows:ident, $op:ident) => {
                let (pairs, rest) = $rows.as_chunks::<2>();
                for [a, b] in pairs {
                    for i in 0..BLOCK / 2 {
                        let (a, b) = unsafe {
                            (
                                _mm256_load_si256(a.as_ptr().add(start + 32 * i).cast()),
                                _mm256_load_si256(b.as_ptr().add(start + 32 * i).cast()),
                            )
                        };
                        block[2 * i] = $op(
                            block[2 * i],
                            _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a, b)),
                        );
                        block[2 * i + 1] = $op(
                            block[2 * i + 1],
                            _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a, b)),
                        );
                    }
                }
                for a in rest {
                    for i in 0..BLOCK / 2 {
                        let a = unsafe { _mm256_load_si256(a.as_ptr().add(start + 32 * i).cast()) };
                        let sign = _mm256_cmpgt_epi8(_mm256_setzero_si256(), a);
                        block[2 * i] = $op(block[2 * i], _mm256_unpacklo_epi8(a, sign));
                        block[2 * i + 1] = $op(block[2 * i + 1], _mm256_unpackhi_epi8(a, sign));
                    }
                }
            };
        }
        bytes!(off, _mm256_sub_epi16);
        bytes!(on, _mm256_add_epi16);
        for (i, &sum) in block.iter().enumerate() {
            unsafe { _mm256_store_si256(after.0.as_mut_ptr().add(start + 16 * i).cast(), sum) };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weighted_avx2(sums: &Row<BOTH>, weights: [&Row<SIZE>; 2]) -> i32 {
    let mut totals = [_mm256_setzero_si256(); 4];
    for (side, weights) in weights.into_iter().enumerate() {
        for i in 0..SIZE / 16 {
            let (s, w) = unsafe {
                (
                    _mm256_load_si256(sums.0.as_ptr().add(side * SIZE + 16 * i).cast()),
                    _mm256_load_si256(weights.0.as_ptr().add(16 * i).cast()),
                )
            };
            let c = _mm256_min_epi16(
                _mm256_max_epi16(s, _mm256_setzero_si256()),
                _mm256_set1_epi16(QA as i16),
            );
            totals[i % 4] = _mm256_add_epi32(
                totals[i % 4],
                _mm256_madd_epi16(_mm256_mullo_epi16(c, w), c),
            );
        }
    }
    let all = _mm256_add_epi32(
        _mm256_add_epi32(totals[0], totals[1]),
        _mm256_add_epi32(totals[2], totals[3]),
    );
    let four = _mm_add_epi32(
        _mm256_castsi256_si128(all),
        _mm256_extracti128_si256::<1>(all),
    );
    let two = _mm_add_epi32(four, _mm_unpackhi_epi64(four, four));
    _mm_cvtsi128_si32(_mm_add_epi32(two, _mm_shuffle_epi32::<1>(two)))
}
