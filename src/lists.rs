//! Making, scoring and picking moves with AVX-512, up to 32 at a time.
//!
//! These functions do the same as the plain versions in `movegen` and
//! `search`. They may only be called at `Level::Avx512`.

use std::arch::x86_64::*;

use crate::bitboard::Bitboard;
use crate::history::Here;
use crate::movegen::ByKind;
use crate::moves::{List, Move, MoveList};
use crate::types::{Piece, Square};

/// The numbers of all the squares.
const SQUARES: [u8; 64] = {
    let mut squares = [0; 64];
    let mut i = 0;
    while i < 64 {
        squares[i] = i as u8;
        i += 1;
    }
    squares
};

/// Adds the moves of a piece from `from` to all the squares in `to`.
///
/// One instruction picks the numbers of those squares out of the list of
/// all 64. There are never more than 32, as a queen has at most 27 moves.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi2,popcnt")]
#[inline]
pub fn push_moves(moves: &mut MoveList, from: Square, to: Bitboard, enemy: Bitboard) {
    let squares = unsafe { _mm512_loadu_si512(SQUARES.as_ptr().cast()) };
    let squares = _mm512_castsi512_si256(_mm512_maskz_compress_epi8(to.0, squares));
    let quiet = _mm512_add_epi16(
        _mm512_slli_epi16::<6>(_mm512_cvtepu8_epi16(squares)),
        word(Move::new(from, Square::new(0), Move::QUIET).bits()),
    );
    // Which moves of the list capture something.
    let captures = _pext_u64(enemy.0, to.0) as u32;
    let all = _mm512_mask_add_epi16(quiet, captures, quiet, word(Move::CAPTURE << 12));
    unsafe { moves.push_many(all, to.0.count_ones() as usize) };
}

/// The position of the highest score from `i` on. The first of equal scores
/// wins.
#[target_feature(enable = "avx512f,bmi1")]
pub fn highest(scores: &[i32], i: usize) -> usize {
    let scores = &scores[i..];
    let lowest = _mm512_set1_epi32(i32::MIN);
    // Past the end there are only lowest scores.
    let load = |at: usize| {
        let left = scores.len() - at;
        let some = if left >= 16 { !0 } else { (1 << left) - 1 };
        unsafe { _mm512_mask_loadu_epi32(lowest, some, scores.as_ptr().add(at)) }
    };
    let mut top = lowest;
    for at in (0..scores.len()).step_by(16) {
        top = _mm512_max_epi32(top, load(at));
    }
    let top = _mm512_set1_epi32(_mm512_reduce_max_epi32(top));
    for at in (0..scores.len()).step_by(16) {
        let found = _mm512_cmpeq_epi32_mask(load(at), top);
        if found != 0 {
            return i + at + found.trailing_zeros() as usize;
        }
    }
    unreachable!("there are no scores");
}

/// What `score_quiet` has to know about the position.
pub struct Scoring<'a> {
    pub pieces: &'a [Option<Piece>; 64],
    pub history: &'a Here<'a>,
    /// By kind of piece, the squares attacked by something cheaper.
    pub by_cheaper: &'a ByKind,
    /// By kind of piece, how much it counts to get away from there.
    pub threat: &'a [i32; 6],
    /// By kind of piece, where it attacks something worth more, and how much
    /// that counts.
    pub attacking: &'a ByKind,
    pub attack: i32,
    /// The piece that would be lost by passing, and how much it counts to
    /// move it.
    pub target: Option<Square>,
    pub escape: i32,
}

/// Adds the scores of all `moves` to `scores`, as if they were quiet.
///
/// Returns the ones that need another score, a bit for each: those that
/// aren't quiet, and the ones in `special`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi1,popcnt")]
pub fn score_quiet(
    moves: &[Move],
    position: &Scoring,
    special: [Option<Move>; 3],
    scores: &mut List<i32>,
) -> [u64; 4] {
    // Two bytes for each square: the color and the kind.
    const _: () = assert!(size_of::<[Option<Piece>; 64]>() == 128);
    let pieces = position.pieces.as_ptr().cast::<__m512i>();
    let pieces = unsafe { [pieces.read_unaligned(), pieces.add(1).read_unaligned()] };
    // No move has all its bits set.
    let special = special.map(|mv| word(mv.map_or(!0, Move::bits)));

    // A byte for each square, all ones or all zeros. A square's number in
    // the low half of a word looks up its byte. The high half is no use.
    let table = |set: Bitboard| _mm512_movm_epi8(set.0);
    let has = |table, squares| {
        _mm512_test_epi16_mask(_mm512_permutexvar_epi8(squares, table), word(0xff))
    };
    let attacked = table(position.history.attacked);
    // All but the king, which nothing here is about.
    let kinds = [0, 1, 2, 3, 4].map(|kind| {
        (
            word(kind as u16),
            table(position.by_cheaper[kind]),
            word(position.threat[kind] as u16),
            table(position.attacking[kind]),
        )
    });
    let attack = word(position.attack as u16);
    // No move starts from a square this high.
    let target = word(position.target.map_or(!0, |square| square.index() as u16));
    let escape = word(position.escape as u16);

    let mut others = [0; 4];
    for (part, moves) in moves.chunks(32).enumerate() {
        let some = !0u32 >> (32 - moves.len());
        let moves_now = unsafe { _mm512_maskz_loadu_epi16(some, moves.as_ptr().cast()) };
        let flags = word((Move::CAPTURE | Move::PROMOTION) << 12);
        let mut other = _mm512_test_epi16_mask(moves_now, flags);
        for mv in special {
            other |= _mm512_cmpeq_epi16_mask(moves_now, mv);
        }
        others[part / 2] |= ((other & some) as u64) << (part % 2 * 32);

        let from = _mm512_and_si512(moves_now, word(63));
        let to = _mm512_and_si512(_mm512_srli_epi16::<6>(moves_now), word(63));
        let piece = _mm512_permutex2var_epi16(pieces[0], from, pieces[1]);
        let kind = _mm512_srli_epi16::<8>(piece);

        // The places in the history: six times the color plus the kind,
        // and then the square, as in `Played`.
        let piece = _mm512_maddubs_epi16(piece, word(0x0106));
        let played = _mm512_add_epi16(_mm512_slli_epi16::<6>(piece), to);
        // Whether both squares are attacked, from square and to square.
        let mut alone = _mm512_add_epi16(_mm512_slli_epi16::<6>(from), to);
        alone = _mm512_mask_add_epi16(alone, has(attacked, from), alone, word(2 << 12));
        alone = _mm512_mask_add_epi16(alone, has(attacked, to), alone, word(1 << 12));

        let escapes = _mm512_cmpeq_epi16_mask(from, target);
        let mut points = _mm512_maskz_mov_epi16(escapes, escape);
        for (of_kind, danger, threat, attacking) in kinds {
            let these = _mm512_cmpeq_epi16_mask(kind, of_kind);
            let (saved, lost) = (these & has(danger, from), these & has(danger, to));
            points = _mm512_mask_add_epi16(points, saved, points, threat);
            points = _mm512_mask_sub_epi16(points, lost, points, threat);
            points = _mm512_mask_add_epi16(points, these & has(attacking, to), points, attack);
        }

        // Instructions that look up many numbers at once exist too, but on
        // many processors they are slower than this.
        let (alone, played) = (words(alone), words(played));
        let points = words(points);
        let [reply, follow_up] = position.history.after;
        let history = position.history.alone.as_flattened().as_flattened();
        for i in 0..moves.len() {
            let (alone, played) = (alone[i] as usize, played[i] as usize);
            // A piece and two squares are always inside the tables.
            debug_assert!(alone < history.len() && played < reply.len());
            let score = unsafe {
                *history.get_unchecked(alone) as i32
                    + *reply.get_unchecked(played) as i32
                    + *follow_up.get_unchecked(played) as i32
            };
            scores.push(score + points[i] as i16 as i32);
        }
    }
    others
}

#[target_feature(enable = "avx512f")]
#[inline]
fn word(value: u16) -> __m512i {
    _mm512_set1_epi16(value as i16)
}

#[target_feature(enable = "avx512f")]
#[inline]
fn words(lanes: __m512i) -> [u16; 32] {
    let mut words = [0; 32];
    unsafe { _mm512_storeu_si512(words.as_mut_ptr().cast(), lanes) };
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::processor::{Level, level};

    #[test]
    fn finds_the_first_of_the_highest() {
        if level() < Level::Avx512 {
            return;
        }
        for len in 1..100 {
            let scores: Vec<i32> = (0..len).map(|i| i * 37 % 23 - 30).collect();
            for i in 0..scores.len() {
                let top = scores[i..].iter().max().unwrap();
                let first = i + scores[i..].iter().position(|s| s == top).unwrap();
                assert_eq!(unsafe { highest(&scores, i) }, first);
            }
        }
        assert_eq!(unsafe { highest(&[i32::MIN; 3], 1) }, 1);
    }

    #[test]
    fn lists_the_same_moves() {
        if level() < Level::Avx512 {
            return;
        }
        let from = Square::new(27);
        let mut seed = 12345u64;
        for _ in 0..1000 {
            let mut random = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let (to, enemy) = (random() & random() & random(), random());
            let mut plain = MoveList::new();
            for to in Bitboard(to) {
                let captures = Bitboard(enemy).contains(to);
                let flag = if captures { Move::CAPTURE } else { Move::QUIET };
                plain.push(Move::new(from, to, flag));
            }
            let mut fast = MoveList::new();
            unsafe { push_moves(&mut fast, from, Bitboard(to), Bitboard(enemy)) };
            assert!(plain[..] == fast[..]);
        }
    }
}
