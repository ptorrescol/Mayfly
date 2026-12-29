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
//! The magic numbers were found by trying random candidates until one
//! worked for each square. The compiler fills in the tables with them, so
//! they are part of the program.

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
    SLIDERS.table[SLIDERS.bishop[sq.index()].index(occupied.0)]
}

pub fn rook_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    SLIDERS.table[SLIDERS.rook[sq.index()].index(occupied.0)]
}

pub fn queen_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    bishop_attacks(sq, occupied) | rook_attacks(sq, occupied)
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

#[derive(Clone, Copy)]
struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: u32,
}

impl Magic {
    #[inline]
    const fn index(&self, occupied: u64) -> usize {
        let key = (occupied & self.mask).wrapping_mul(self.magic) >> self.shift;
        self.offset as usize + key as usize
    }
}

struct SliderTables {
    bishop: [Magic; 64],
    rook: [Magic; 64],
    /// Attack sets for every square and blocker pattern, both piece
    /// types, back to back. Each Magic knows where its slice starts.
    table: [Bitboard; TABLE_SIZE],
}

/// 2^n for every square, where n is how many squares are in its mask.
const TABLE_SIZE: usize = 5_248 + 102_400;

/// Filled in by the compiler, so it's ready when the program starts.
#[allow(long_running_const_eval)]
static SLIDERS: SliderTables = {
    let mut table = [Bitboard::EMPTY; TABLE_SIZE];
    let bishop = fill(&mut table, 0, &BISHOP_DIRS, &BISHOP_MAGICS);
    let rook = fill(&mut table, 5_248, &ROOK_DIRS, &ROOK_MAGICS);
    SliderTables {
        bishop,
        rook,
        table,
    }
};

/// Fills in the attack sets of one piece type, from `offset` on.
const fn fill(
    table: &mut [Bitboard; TABLE_SIZE],
    mut offset: usize,
    dirs: &[(i8, i8); 4],
    magics: &[u64; 64],
) -> [Magic; 64] {
    let empty = Magic {
        mask: 0,
        magic: 0,
        shift: 0,
        offset: 0,
    };
    let mut all = [empty; 64];
    let mut sq = 0;
    while sq < 64 {
        let mask = relevant_mask(sq, dirs);
        let magic = Magic {
            mask,
            magic: magics[sq],
            shift: 64 - mask.count_ones(),
            offset: offset as u32,
        };
        // Every subset of the mask (the "Carry-Rippler" trick).
        let mut subset = 0u64;
        loop {
            let attacks = slow_slider_attacks(sq, subset, dirs);
            let slot = &mut table[magic.index(subset)];
            // Two blocker patterns may only share a slot if they lead to
            // the same attacks.
            assert!(slot.is_empty() || slot.0 == attacks);
            *slot = Bitboard(attacks);
            subset = subset.wrapping_sub(mask) & mask;
            if subset == 0 {
                break;
            }
        }
        offset += 1 << mask.count_ones();
        all[sq] = magic;
        sq += 1;
    }
    all
}

/// Walks each direction from `sq` until the edge or the first blocker
/// (which is included, since it can be captured). This is the slow,
/// obviously-correct version the tables are filled from.
const fn slow_slider_attacks(sq: usize, occupied: u64, dirs: &[(i8, i8); 4]) -> u64 {
    let mut attacks = 0;
    let mut i = 0;
    while i < 4 {
        let (df, dr) = dirs[i];
        let (mut f, mut r) = ((sq % 8) as i8 + df, (sq / 8) as i8 + dr);
        while f >= 0 && f < 8 && r >= 0 && r < 8 {
            let bit = 1u64 << (r * 8 + f);
            attacks |= bit;
            if occupied & bit != 0 {
                break;
            }
            (f, r) = (f + df, r + dr);
        }
        i += 1;
    }
    attacks
}

/// The squares whose occupancy can change the slider's attacks: every
/// ray square except the last one before the edge.
const fn relevant_mask(sq: usize, dirs: &[(i8, i8); 4]) -> u64 {
    let mut mask = 0;
    let mut i = 0;
    while i < 4 {
        let (df, dr) = dirs[i];
        let ray = ray(sq, df, dr);
        // The last square of the ray is the one furthest from `sq`.
        let last = if df + 8 * dr > 0 {
            1u64 << 63 >> (ray.leading_zeros() % 64)
        } else {
            ray & ray.wrapping_neg()
        };
        mask |= ray & !last;
        i += 1;
    }
    mask
}

// Found once by trying random numbers with few bits set until one worked
// for each square. The compiler checks them again in `fill`.
#[rustfmt::skip]
const BISHOP_MAGICS: [u64; 64] = [
    0x8008_0298_0200_2200, 0x4291_0408_0880_2804, 0x0008_1800_4080_0300, 0x0008_8a02_02aa_1050,
    0x0004_10a8_0000_0000, 0x0009_1008_0404_0009, 0x0801_1401_2108_0011, 0xa040_8084_0082_4000,
    0x0000_08a0_0404_0048, 0x0600_2004_4080_8114, 0x2020_4104_0120_4403, 0x0004_0410_6200_c001,
    0x0100_0110_4080_0026, 0x0008_0088_200a_0820, 0x0008_0048_0464_2080, 0x4000_0044_0298_1800,
    0x0710_0022_2002_0088, 0x2010_8082_0202_0402, 0x8010_0808_4400_2820, 0x800c_0001_2402_8000,
    0x0002_0004_2201_0040, 0x6438_4022_0042_2000, 0x0010_a100_4c0c_2000, 0x000a_00e1_0901_0190,
    0x0802_2010_4004_14c0, 0x8428_0222_2024_0101, 0x0008_0880_0404_0010, 0x0008_0800_0022_0020,
    0x0421_0100_0010_4000, 0x2191_0208_2500_a000, 0x0018_0080_4212_0150, 0x0210_8020_a09c_0402,
    0x301c_2020_0089_0208, 0xa004_0220_0008_0100, 0x100c_0241_0088_1200, 0x8000_0808_0046_0a00,
    0x1004_0108_0444_0040, 0x420c_9200_8004_1000, 0x0501_8c01_1444_0100, 0x0004_0100_308a_0080,
    0x0020_8210_4280_1000, 0x0202_0261_2000_1c02, 0x0002_0010_4400_0800, 0x20aa_8442_0080_0801,
    0x0000_0120_1100_1200, 0x0860_2090_0880_8042, 0x0008_1000_80a8_0200, 0x0808_0200_5042_0201,
    0x0005_1c01_04c0_0000, 0x0000_8401_0882_0022, 0x000a_4618_4208_0004, 0x2400_4009_1488_0002,
    0x0004_0040_1024_81b4, 0x2104_a142_0202_0060, 0x0004_0810_4102_0060, 0x00a0_8400_8200_5100,
    0x0000_4122_1010_1482, 0x0108_5042_0804_2210, 0x0000_2004_4c04_0405, 0x4140_0502_0605_1401,
    0x0122_0080_5182_0200, 0x0082_8004_2810_9100, 0x9104_0424_5444_0401, 0x141e_200c_0082_0848,
];
#[rustfmt::skip]
const ROOK_MAGICS: [u64; 64] = [
    0x0280_0388_6040_0010, 0x0980_2000_4000_b080, 0x2100_1100_0840_2002, 0x0880_0800_8104_1000,
    0x0200_0200_2004_1008, 0x2300_0400_0801_0012, 0x0c00_2830_0400_8201, 0x0180_0100_0040_7a80,
    0x0168_8000_8040_0020, 0x0010_4000_4020_1000, 0x1001_0020_0100_1048, 0x1001_0024_0810_0100,
    0x0801_0004_0801_0012, 0x4001_0002_0900_0400, 0x08a2_0004_c802_0001, 0x2002_8011_4500_2280,
    0x0080_8600_2100_4200, 0x0010_00c0_0940_2002, 0x00b0_0020_0400_2800, 0x100a_8080_1002_0800,
    0x8101_0100_0800_0410, 0x0244_0080_0200_0480, 0x0000_0400_1081_0208, 0x2000_0200_0044_8534,
    0x4104_4004_8000_8033, 0x0000_8101_0020_4000, 0x0440_4309_0020_0010, 0x4600_2409_0010_0100,
    0x0060_0800_8004_0080, 0x0001_0003_0008_0400, 0x0004_0844_0001_1002, 0x0023_0402_0000_8041,
    0x0580_0500_4300_2080, 0x0400_8040_0280_2008, 0x0001_0020_0100_4010, 0x1000_2009_0100_1000,
    0x4410_8008_0180_0c00, 0xa012_0038_0600_1004, 0x0020_1001_0400_8802, 0x0004_8084_0200_0041,
    0x0010_4001_7089_8000, 0x0080_5000_2000_4004, 0x1040_4080_1202_0020, 0x8010_0400_0800_4040,
    0x2001_0801_0011_0004, 0x0000_0200_0400_8080, 0x0021_0108_1004_0002, 0x0800_008c_4302_0024,
    0x0000_8000_2100_5100, 0x0070_2010_4000_8080, 0x0000_d042_8200_6a00, 0x0010_0144_0008_0240,
    0x0001_0801_1005_0100, 0x0012_0008_1024_0600, 0x0402_0008_0104_0200, 0x0281_0010_8a00_4100,
    0x0050_8003_0010_2045, 0x8208_2100_4012_0882, 0x8010_6001_0118_3441, 0x020b_0009_1000_6045,
    0x0241_0010_0248_0005, 0x0081_0004_0088_0241, 0x0000_0090_0802_4124, 0x0048_1229_8041_0402,
];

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
        let mut seed = 12345u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..2000 {
            let occ = random() & random();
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

    #[test]
    fn lines_between_squares() {
        assert_eq!(between(sq("b2"), sq("e5")), squares(&["c3", "d4"]));
        assert_eq!(between(sq("h4"), sq("h7")), squares(&["h5", "h6"]));
        assert_eq!(between(sq("a1"), sq("b1")), Bitboard::EMPTY);
        assert_eq!(between(sq("a1"), sq("b3")), Bitboard::EMPTY);
        assert_eq!(
            line_through(sq("c1"), sq("a3")),
            squares(&["a3", "b2", "c1"])
        );
        assert_eq!(line_through(sq("d2"), sq("d7")), Bitboard::file(3));
        assert_eq!(line_through(sq("a1"), sq("b3")), Bitboard::EMPTY);
    }
}
