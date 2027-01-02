//! Extra inputs of the network: which piece attacks or protects which.
//!
//! There is one input for every way a piece on one square can hit a piece
//! on another, such as "a white knight on f3 attacks a black pawn on e5".
//! An attack on a piece of the same color protects it. Attacks on kings are
//! left out, as the search notices checks itself, and so are attacks by
//! kings. That makes about 80,000 inputs, and a usual position has a few
//! dozen of them on.
//!
//! A move can switch many at once, because pieces further away may see
//! through a square that was blocked before. To find them quickly, each
//! position remembers which squares every piece reaches. Only the pieces
//! that reach a changed square have to be looked at again. What is new and
//! what is gone then goes to the accumulator in `nnue.rs`.

use std::mem::MaybeUninit;
use std::sync::LazyLock;

use crate::attacks;
use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::types::{Color, Piece, PieceKind, Square};

/// Attacks, each packed as from square, to square, attacker, victim.
pub struct List {
    items: [MaybeUninit<u32>; 256],
    len: usize,
}

impl List {
    #[inline]
    pub fn new() -> List {
        List {
            items: [const { MaybeUninit::uninit() }; 256],
            len: 0,
        }
    }

    pub fn all(&self) -> &[u32] {
        // Safe because `add` has written the first `len`.
        unsafe { std::slice::from_raw_parts(self.items.as_ptr().cast(), self.len) }
    }

    #[inline]
    fn add(&mut self, at: &[Option<Piece>; 64], from: Square, attacker: u32, hit: Bitboard) {
        for to in hit {
            let victim = code(at[to.index()].unwrap());
            self.items[self.len].write(attacker | (to.index() << 8) as u32 | victim);
            self.len += 1;
        }
        debug_assert!(attacker >> 14 == from.index() as u32);
    }
}

#[inline]
fn code(piece: Piece) -> u32 {
    (piece.color.index() * 6 + piece.kind.index()) as u32
}

#[inline]
fn attacker(piece: Piece, from: Square) -> u32 {
    (from.index() << 14) as u32 | code(piece) << 4
}

/// What the attacks of a position need to be compared with another's.
#[derive(Clone)]
pub struct Attacks {
    kinds: [Bitboard; 6],
    white: Bitboard,
    occupied: Bitboard,
    at: [Option<Piece>; 64],
    /// The squares each piece reaches, up to the first one in its way.
    /// 0 for kings and empty squares.
    reach: [u64; 64],
}

pub struct Tables {
    /// For each piece as a side sees it and each square: the squares it
    /// can reach on an empty board, and the number of its first input.
    pieces: [[(u64, u32); 64]; 16],
    pub size: usize,
}

pub static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let mut t = Tables {
        pieces: [[(0, 0); 64]; 16],
        size: 0,
    };
    let none = Bitboard(0);
    let mut n = 0;
    for side in Color::ALL {
        for k in 0..5 {
            for s in 0..64u8 {
                let sq = Square::from_coords(s % 8, s / 8);
                let m = match k {
                    0 if (1..7).contains(&(s / 8)) => attacks::pawn_attacks(side, sq).0,
                    0 => 0,
                    1 => attacks::knight_attacks(sq).0,
                    2 => attacks::bishop_attacks(sq, none).0,
                    3 => attacks::rook_attacks(sq, none).0,
                    _ => attacks::queen_attacks(sq, none).0,
                };
                t.pieces[side.index() * 6 + k][s as usize] = (m, n);
                n += m.count_ones() * 12;
            }
        }
    }
    t.size = n as usize;
    t
});

impl Attacks {
    pub const EMPTY: Attacks = Attacks {
        kinds: [Bitboard(0); 6],
        white: Bitboard(0),
        occupied: Bitboard(0),
        at: [None; 64],
        reach: [0; 64],
    };

    /// The pieces that can be attacked. Checks are not worth an input.
    fn targets(&self) -> Bitboard {
        self.occupied & !self.kinds[PieceKind::King.index()]
    }

    /// Notes where the pieces stand.
    pub fn place(&mut self, board: &Board) {
        self.kinds = PieceKind::ALL.map(|kind| board.kind(kind));
        self.white = board.color(Color::White);
        self.occupied = board.occupied();
        self.at = *board.mailbox();
    }

    /// Finds the attacks, and lists what is new and gone since `old`.
    pub fn follow(&mut self, old: &Attacks, on: &mut List, off: &mut List) {
        let mut changed = (self.white ^ old.white) | (self.occupied ^ old.occupied);
        for k in 0..6 {
            changed |= self.kinds[k] ^ old.kinds[k];
        }
        let occupied = self.occupied;
        let (targets, old_targets) = (self.targets(), old.targets());
        // An attack can only change if a square it reaches did.
        let touched = Bitboard(touched(&old.reach, &mut self.reach, changed.0));
        for from in changed & old.occupied {
            let piece = old.at[from.index()].unwrap();
            let hit = Bitboard(old.reach[from.index()]) & old_targets;
            off.add(&old.at, from, attacker(piece, from), hit);
            self.reach[from.index()] = 0;
        }
        for from in changed & occupied {
            let piece = self.at[from.index()].unwrap();
            let reach = reach(piece, from, occupied);
            self.reach[from.index()] = reach.0;
            on.add(&self.at, from, attacker(piece, from), reach & targets);
        }
        for from in touched & !changed {
            let piece = self.at[from.index()].unwrap();
            let reach = reach(piece, from, occupied);
            let before = Bitboard(old.reach[from.index()]) & old_targets;
            let hit = reach & targets;
            self.reach[from.index()] = reach.0;
            let key = attacker(piece, from);
            off.add(&old.at, from, key, before & (changed | !hit));
            on.add(&self.at, from, key, hit & (changed | !before));
        }
    }

    /// All attacks of the noted position.
    pub fn list(&self) -> List {
        let mut all = List::new();
        for from in self.occupied {
            let piece = self.at[from.index()].unwrap();
            all.add(
                &self.at,
                from,
                attacker(piece, from),
                Bitboard(self.reach[from.index()]) & self.targets(),
            );
        }
        all
    }
}

fn reach(piece: Piece, from: Square, occupied: Bitboard) -> Bitboard {
    match piece.kind {
        PieceKind::Pawn => attacks::pawn_attacks(piece.color, from),
        PieceKind::Knight => attacks::knight_attacks(from),
        PieceKind::Bishop => attacks::bishop_attacks(from, occupied),
        PieceKind::Rook => attacks::rook_attacks(from, occupied),
        PieceKind::Queen => attacks::queen_attacks(from, occupied),
        PieceKind::King => Bitboard(0),
    }
}

/// Copies `old` and returns the squares whose set has one of `changed`.
#[inline]
fn touched(old: &[u64; 64], new: &mut [u64; 64], changed: u64) -> u64 {
    #[cfg(target_feature = "avx2")]
    unsafe {
        use std::arch::x86_64::*;
        let (mask, zero) = (_mm256_set1_epi64x(changed as i64), _mm256_setzero_si256());
        let mut out = 0u64;
        for i in 0..16 {
            let v = _mm256_loadu_si256(old.as_ptr().add(4 * i).cast());
            _mm256_storeu_si256(new.as_mut_ptr().add(4 * i).cast(), v);
            let none = _mm256_cmpeq_epi64(_mm256_and_si256(v, mask), zero);
            out |= ((!_mm256_movemask_pd(_mm256_castsi256_pd(none)) & 15) as u64) << (4 * i);
        }
        out
    }
    #[cfg(not(target_feature = "avx2"))]
    {
        *new = *old;
        (0..64).fold(0, |out, i| out | ((old[i] & changed != 0) as u64) << i)
    }
}

/// The input's number for a side. `turn` flips the squares.
#[inline]
pub fn input(t: &Tables, item: u32, side: usize, turn: usize) -> usize {
    const SEEN: [[u8; 16]; 2] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 0, 0, 0],
        [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 0, 0, 0, 0],
    ];
    let (from, to) = (
        (item >> 14) as usize ^ turn,
        (item >> 8 & 63) as usize ^ turn,
    );
    let seen = &SEEN[side];
    let (attacker, victim) = (seen[(item >> 4 & 15) as usize], seen[(item & 15) as usize]);
    let (reach, base) = t.pieces[attacker as usize & 15][from & 63];
    let nth = (reach & ((1u64 << (to & 63)) - 1)).count_ones();
    (base + nth * 12) as usize + victim as usize
}
