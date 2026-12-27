//! Correcting the evaluation while playing.
//!
//! The neural network is wrong in some kinds of positions more than in
//! others. During a game the same kinds keep coming up: the pawns hardly
//! change, and neither do most of the pieces. So the search can notice.
//! Whenever it has looked at a position properly, it compares the result
//! with what the network said at first sight. If the network keeps being
//! too optimistic with these pawns, say, its score is lowered a little the
//! next time they are on the board.
//!
//! Four things are remembered about a position, each on its own:
//! - where the pawns of both sides are;
//! - where the white pieces are;
//! - where the black pieces are;
//! - the last move.
//!
//! What was learnt about each is added up to correct the score. This only
//! ever shifts it by a fraction of a pawn or two, but it makes the search
//! skip the right positions more often.

use crate::board::Board;
use crate::history::Played;
use crate::types::{Color, PieceKind};

/// Slots per table, a power of two. Different positions may share a slot,
/// which does little harm.
const SLOTS: usize = 1 << SLOT_BITS;
const SLOT_BITS: u32 = 14;

/// What is learnt stays between minus this and this.
const LIMIT: i32 = 1_024;

/// The most that one search result can teach.
const STEP_MAX: i32 = 256;

/// The most, in centipawns, that each thing can shift the score.
const PAWNS: i32 = 64;
const PIECES: i32 = 64;
const LAST_MOVE: i32 = 64;

/// One number for each side to move.
type Slot = [i16; 2];

pub struct Correction {
    /// By where all the pawns are.
    pawns: Vec<Slot>,
    /// By where the pieces of one color are, for both colors.
    pieces: [Vec<Slot>; 2],
    /// By the last move.
    last_move: Vec<Slot>,
}

impl Default for Correction {
    fn default() -> Correction {
        Correction::new()
    }
}

impl Correction {
    pub fn new() -> Correction {
        let table = || vec![[0; 2]; SLOTS];
        Correction {
            pawns: table(),
            pieces: [table(), table()],
            last_move: vec![[0; 2]; Played::COUNT],
        }
    }

    /// Forgets everything, for a new game.
    pub fn clear(&mut self) {
        *self = Correction::new();
    }

    /// What to add to the network's score of `board`, from the side to
    /// move's point of view. `last` is the move that led there, if known.
    pub fn get(&self, board: &Board, last: Option<Played>) -> i32 {
        let side = board.side_to_move.index();
        let mut sum = PAWNS * self.pawns[pawn_slot(board)][side] as i32;
        for color in Color::ALL {
            let slot = piece_slot(board, color);
            sum += PIECES * self.pieces[color.index()][slot][side] as i32;
        }
        if let Some(last) = last {
            sum += LAST_MOVE * self.last_move[last.index()][side] as i32;
        }
        sum / LIMIT
    }

    /// A search `depth` plies deep found that the score of `board` was off
    /// by `error`. Deeper searches are more reliable, so they count for
    /// more.
    pub fn learn(&mut self, board: &Board, last: Option<Played>, error: i32, depth: i32) {
        let step = (error * depth / 8).clamp(-STEP_MAX, STEP_MAX);
        let side = board.side_to_move.index();
        adjust(&mut self.pawns[pawn_slot(board)][side], step);
        for color in Color::ALL {
            let slot = piece_slot(board, color);
            adjust(&mut self.pieces[color.index()][slot][side], step);
        }
        if let Some(last) = last {
            adjust(&mut self.last_move[last.index()][side], step);
        }
    }
}

/// Adds `step`, but less of it the closer the value already is to the
/// limit on that side, so it never gets past.
fn adjust(value: &mut i16, step: i32) {
    let old = *value as i32;
    *value = (old + step - old * step.abs() / LIMIT) as i16;
}

fn pawn_slot(board: &Board) -> usize {
    let white = board.pieces(Color::White, PieceKind::Pawn).0;
    let black = board.pieces(Color::Black, PieceKind::Pawn).0;
    slot(mix(mix(white) ^ black))
}

fn piece_slot(board: &Board, color: Color) -> usize {
    use PieceKind::*;
    let mut key = 0;
    for kind in [Knight, Bishop, Rook, Queen, King] {
        key = mix(key ^ board.pieces(color, kind).0);
    }
    slot(mix(key))
}

/// Scrambles the bits, so that similar positions end up far apart.
fn mix(bits: u64) -> u64 {
    let bits = bits.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    bits ^ (bits >> 32)
}

fn slot(key: u64) -> usize {
    (key >> (64 - SLOT_BITS)) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_which_way_the_score_is_off() {
        let board = Board::startpos();
        let mut correction = Correction::new();
        assert_eq!(correction.get(&board, None), 0);
        for _ in 0..20 {
            correction.learn(&board, None, 60, 6);
        }
        assert!(correction.get(&board, None) > 0);
        for _ in 0..100 {
            correction.learn(&board, None, -60, 6);
        }
        assert!(correction.get(&board, None) < 0);
        correction.clear();
        assert_eq!(correction.get(&board, None), 0);
    }

    #[test]
    fn carries_over_to_similar_positions() {
        let start = Board::startpos();
        let mut correction = Correction::new();
        for _ in 0..20 {
            correction.learn(&start, None, 60, 6);
        }
        // Same pawns and same black pieces, but the knight has moved.
        let similar =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 1").unwrap();
        let other = Board::from_fen("4k3/8/8/3p4/8/3P4/8/4K3 w - - 0 1").unwrap();
        let known = correction.get(&start, None);
        let carried = correction.get(&similar, None);
        assert!(0 < carried && carried < known, "{carried} of {known}");
        assert_eq!(correction.get(&other, None), 0);
    }

    #[test]
    fn stays_within_the_limit() {
        let board = Board::startpos();
        let mut correction = Correction::new();
        for _ in 0..10_000 {
            correction.learn(&board, None, 10_000, 20);
        }
        let most = PAWNS + 2 * PIECES;
        let value = correction.get(&board, None);
        assert!(value > most / 2 && value <= most, "{value}");
    }
}
