//! Attack tables: which squares a piece on a given square attacks.
//!
//! Knights, kings and pawns ("leapers") always attack the same squares
//! from a given square, so those are plain 64-entry tables built at
//! compile time.
//!
//! Bishops, rooks and queens ("sliders") stop at the first piece in each
//! direction, so their attacks depend on the occupancy of the board. We
//! look those up with magic bitboards:
//!
//! 1. Only the squares on the piece's rays matter (the "mask"), and not
//!    the edge squares, because a slider always reaches the edge anyway.
//! 2. Multiplying (occupancy & mask) by a well-chosen "magic" number and
//!    keeping the top bits gives a small index that is unique for every
//!    blocker pattern that leads to different attacks.
//! 3. That index points into a precomputed table of attack sets.
//!
//! The magic numbers are found once at startup by trying random
//! candidates until one works for each square, which takes a few
//! milliseconds.

use std::sync::OnceLock;

use crate::bitboard::Bitboard;
use crate::types::{Color, Square};

const KNIGHT_DELTAS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];
const KING_DELTAS: [(i8, i8); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];
const WHITE_PAWN_DELTAS: [(i8, i8); 2] = [(-1, 1), (1, 1)];
const BLACK_PAWN_DELTAS: [(i8, i8); 2] = [(-1, -1), (1, -1)];

const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

/// For every square, the squares reachable by one of the (file, rank)
/// steps that stays on the board.
const fn leaper_table(deltas: &[(i8, i8)]) -> [Bitboard; 64] {
    let mut table = [Bitboard(0); 64];
    let mut sq = 0;
    while sq < 64 {
        let file = (sq % 8) as i8;
        let rank = (sq / 8) as i8;
        let mut bits = 0u64;
        let mut i = 0;
        while i < deltas.len() {
            let (df, dr) = deltas[i];
            let (f, r) = (file + df, rank + dr);
            if f >= 0 && f < 8 && r >= 0 && r < 8 {
                bits |= 1u64 << (r * 8 + f);
            }
            i += 1;
        }
        table[sq] = Bitboard(bits);
        sq += 1;
    }
    table
}

static KNIGHT_ATTACKS: [Bitboard; 64] = leaper_table(&KNIGHT_DELTAS);
static KING_ATTACKS: [Bitboard; 64] = leaper_table(&KING_DELTAS);
static PAWN_ATTACKS: [[Bitboard; 64]; 2] = [
    leaper_table(&WHITE_PAWN_DELTAS),
    leaper_table(&BLACK_PAWN_DELTAS),
];

pub fn knight_attacks(sq: Square) -> Bitboard {
    KNIGHT_ATTACKS[sq.index()]
}

pub fn king_attacks(sq: Square) -> Bitboard {
    KING_ATTACKS[sq.index()]
}

/// Squares a pawn of `color` on `sq` attacks (captures onto).
pub fn pawn_attacks(color: Color, sq: Square) -> Bitboard {
    PAWN_ATTACKS[color.index()][sq.index()]
}

pub fn bishop_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    let t = sliders();
    t.table[t.bishop[sq.index()].index(occupied.0)]
}

pub fn rook_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    let t = sliders();
    t.table[t.rook[sq.index()].index(occupied.0)]
}

pub fn queen_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    bishop_attacks(sq, occupied) | rook_attacks(sq, occupied)
}

/// Builds the slider tables now instead of on first use, so the delay
/// does not land in the middle of a search.
pub fn init() {
    sliders();
}

/// The squares strictly between two squares, if they are on one rank, file
/// or diagonal. Otherwise none.
pub fn between(a: Square, b: Square) -> Bitboard {
    LINES[a.index()][b.index()].0
}

/// The whole rank, file or diagonal through two squares, from edge to edge.
/// None if they aren't on one.
pub fn line_through(a: Square, b: Square) -> Bitboard {
    LINES[a.index()][b.index()].1
}

/// Both of the above for every pair of squares.
static LINES: [[(Bitboard, Bitboard); 64]; 64] = {
    let mut table = [[(Bitboard::EMPTY, Bitboard::EMPTY); 64]; 64];
    let mut from = 0;
    while from < 64 {
        let mut dir = 0;
        while dir < 8 {
            let (df, dr) = KING_DELTAS[dir];
            let line = ray(from, df, dr) | ray(from, -df, -dr) | 1 << from;
            let (mut f, mut r) = ((from % 8) as i8 + df, (from / 8) as i8 + dr);
            let mut between = 0;
            while f >= 0 && f < 8 && r >= 0 && r < 8 {
                let to = (r * 8 + f) as usize;
                table[from][to] = (Bitboard(between), Bitboard(line));
                between |= 1 << to;
                (f, r) = (f + df, r + dr);
            }
            dir += 1;
        }
        from += 1;
    }
    table
};

/// All squares in one direction from `from`.
const fn ray(from: usize, df: i8, dr: i8) -> u64 {
    let (mut f, mut r) = ((from % 8) as i8 + df, (from / 8) as i8 + dr);
    let mut squares = 0;
    while f >= 0 && f < 8 && r >= 0 && r < 8 {
        squares |= 1 << (r * 8 + f);
        (f, r) = (f + df, r + dr);
    }
    squares
}

// ---------------------------------------------------------------------
// Magic bitboard internals
// ---------------------------------------------------------------------

struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

impl Magic {
    #[inline]
    fn index(&self, occupied: u64) -> usize {
        let key = (occupied & self.mask).wrapping_mul(self.magic) >> self.shift;
        self.offset + key as usize
    }
}

struct SliderTables {
    bishop: Vec<Magic>,
    rook: Vec<Magic>,
    /// Attack sets for every square and blocker pattern, both piece
    /// types, back to back. Each Magic knows where its slice starts.
    table: Vec<Bitboard>,
}

static SLIDERS: OnceLock<SliderTables> = OnceLock::new();

#[inline]
fn sliders() -> &'static SliderTables {
    SLIDERS.get_or_init(SliderTables::build)
}

impl SliderTables {
    fn build() -> SliderTables {
        // Fixed seed, so the engine finds the same magics every run.
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        let mut table = Vec::new();
        let bishop = (0..64)
            .map(|sq| find_magic(sq, &BISHOP_DIRS, &mut rng, &mut table))
            .collect();
        let rook = (0..64)
            .map(|sq| find_magic(sq, &ROOK_DIRS, &mut rng, &mut table))
            .collect();
        SliderTables {
            bishop,
            rook,
            table,
        }
    }
}

/// Walks each direction from `sq` until the edge or the first blocker
/// (which is included, since it can be captured). This is the slow,
/// obviously-correct version the tables are filled from.
fn slow_slider_attacks(sq: usize, occupied: u64, dirs: &[(i8, i8)]) -> u64 {
    let mut attacks = 0u64;
    for &(df, dr) in dirs {
        let (mut f, mut r) = ((sq % 8) as i8, (sq / 8) as i8);
        loop {
            f += df;
            r += dr;
            if !(0..8).contains(&f) || !(0..8).contains(&r) {
                break;
            }
            let bit = 1u64 << (r * 8 + f);
            attacks |= bit;
            if occupied & bit != 0 {
                break;
            }
        }
    }
    attacks
}

/// The squares whose occupancy can change the slider's attacks: every
/// ray square except the last one before the edge.
fn relevant_mask(sq: usize, dirs: &[(i8, i8)]) -> u64 {
    let mut mask = 0u64;
    for &(df, dr) in dirs {
        let (mut f, mut r) = ((sq % 8) as i8, (sq / 8) as i8);
        loop {
            let (nf, nr) = (f + df, r + dr);
            let (nnf, nnr) = (nf + df, nr + dr);
            if !(0..8).contains(&nnf) || !(0..8).contains(&nnr) {
                break;
            }
            mask |= 1u64 << (nr * 8 + nf);
            f = nf;
            r = nr;
        }
    }
    mask
}

fn find_magic(
    sq: usize,
    dirs: &[(i8, i8)],
    rng: &mut XorShift,
    table: &mut Vec<Bitboard>,
) -> Magic {
    let mask = relevant_mask(sq, dirs);
    let bits = mask.count_ones();
    let size = 1usize << bits;

    // Every subset of the mask (the "Carry-Rippler" trick), paired with
    // the attacks it produces.
    let mut occupancies = Vec::with_capacity(size);
    let mut attacks = Vec::with_capacity(size);
    let mut subset = 0u64;
    loop {
        occupancies.push(subset);
        attacks.push(slow_slider_attacks(sq, subset, dirs));
        subset = subset.wrapping_sub(mask) & mask;
        if subset == 0 {
            break;
        }
    }

    let offset = table.len();
    table.resize(offset + size, Bitboard::EMPTY);
    let slot = &mut table[offset..];

    // `tried[i] == attempt` means slot i was filled during this attempt.
    // Saves clearing the slice for every candidate.
    let mut tried = vec![0u32; size];
    let mut attempt = 0u32;

    loop {
        // Numbers with few set bits make better magics.
        let magic = rng.next() & rng.next() & rng.next();
        if (mask.wrapping_mul(magic) >> 56).count_ones() < 6 {
            continue;
        }
        attempt += 1;

        let mut ok = true;
        for (&occ, &att) in occupancies.iter().zip(&attacks) {
            let i = (occ.wrapping_mul(magic) >> (64 - bits)) as usize;
            if tried[i] != attempt {
                tried[i] = attempt;
                slot[i] = Bitboard(att);
            } else if slot[i].0 != att {
                // Two blocker patterns with different attacks collided.
                ok = false;
                break;
            }
        }
        if ok {
            return Magic {
                mask,
                magic,
                shift: 64 - bits,
                offset,
            };
        }
    }
}

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sq(s: &str) -> Square {
        Square::parse(s).unwrap()
    }

    fn squares(list: &[&str]) -> Bitboard {
        list.iter().fold(Bitboard::EMPTY, |bb, s| bb | sq(s).into())
    }

    #[test]
    fn knight() {
        assert_eq!(knight_attacks(sq("a1")), squares(&["b3", "c2"]));
        assert_eq!(knight_attacks(sq("e4")).count(), 8);
        assert_eq!(knight_attacks(sq("h8")), squares(&["g6", "f7"]));
    }

    #[test]
    fn king() {
        assert_eq!(king_attacks(sq("a1")), squares(&["a2", "b1", "b2"]));
        assert_eq!(king_attacks(sq("e4")).count(), 8);
    }

    #[test]
    fn pawns() {
        assert_eq!(pawn_attacks(Color::White, sq("e4")), squares(&["d5", "f5"]));
        assert_eq!(pawn_attacks(Color::Black, sq("e4")), squares(&["d3", "f3"]));
        assert_eq!(pawn_attacks(Color::White, sq("a2")), squares(&["b3"]));
        assert_eq!(pawn_attacks(Color::Black, sq("h7")), squares(&["g6"]));
    }

    #[test]
    fn rook_with_blockers() {
        let occ = squares(&["d6", "b4", "d2"]);
        let expected = squares(&["d5", "d6", "c4", "b4", "e4", "f4", "g4", "h4", "d3", "d2"]);
        assert_eq!(rook_attacks(sq("d4"), occ), expected);
        assert_eq!(rook_attacks(sq("a1"), Bitboard::EMPTY).count(), 14);
    }

    #[test]
    fn bishop_with_blockers() {
        let occ = squares(&["f6", "b2"]);
        let expected = squares(&["e5", "f6", "c3", "b2", "c5", "b6", "a7", "e3", "f2", "g1"]);
        assert_eq!(bishop_attacks(sq("d4"), occ), expected);
        assert_eq!(bishop_attacks(sq("a1"), Bitboard::EMPTY).count(), 7);
    }

    #[test]
    fn magics_match_slow_version() {
        // Pseudo-random occupancies, compared against the ray walker.
        let mut rng = XorShift(12345);
        for _ in 0..2000 {
            let occ = rng.next() & rng.next();
            for i in 0..64 {
                let s = Square::new(i as u8);
                let b = Bitboard(occ);
                assert_eq!(
                    rook_attacks(s, b).0,
                    slow_slider_attacks(i, occ, &ROOK_DIRS)
                );
                assert_eq!(
                    bishop_attacks(s, b).0,
                    slow_slider_attacks(i, occ, &BISHOP_DIRS)
                );
            }
        }
    }
}
