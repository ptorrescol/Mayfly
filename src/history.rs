//! What the search remembers about quiet moves: which ones turned out well,
//! and which ones didn't.
//!
//! A capture can be judged by what it wins, but a quiet move doesn't show
//! on its own whether it's any good. So the search keeps count. When a
//! quiet move causes a cutoff its score goes up, and the quiet moves tried
//! before it, which were a waste of time, go down.
//!
//! Every move is counted three times over:
//! - on its own, by the squares it goes from and to;
//! - as a reply to the opponent's last move;
//! - as a follow-up to our own last move.
//!
//! The last two are what makes it specific. A knight retreat is nothing
//! special in general, but it may well be the answer whenever a pawn has
//! just attacked that knight. All three scores added up are the guess.
//!
//! The search uses it twice: to try the promising moves first, and to
//! decide how closely to look at the later ones.
//!
//! It is all kept from one move of the game to the next, because a good
//! reply is usually still good two plies later. In very fast games there
//! would hardly be time to learn it again.

use crate::board::Board;
use crate::moves::Move;

/// Scores stay between minus this and this.
const LIMIT: i32 = 16_384;

/// How much one cutoff counts: this, times the depth squared, up to the
/// maximum. Deeper cutoffs save more work, so they count for more.
const BONUS: i32 = 32;
const BONUS_MAX: i32 = 2_400;

/// Kinds of piece (of both colors) times squares.
const PLAYED: usize = 12 * 64;

/// A move seen as "this piece went to that square".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Played(u16);

impl Played {
    /// `mv` has not been played yet on `board`.
    pub fn new(board: &Board, mv: Move) -> Played {
        let piece = board
            .piece_on(mv.from())
            .expect("a move starts from a piece");
        let piece = piece.color.index() * 6 + piece.kind.index();
        Played((piece * 64 + mv.to().index()) as u16)
    }

    /// How many there are.
    pub const COUNT: usize = PLAYED;

    /// Its number, below `COUNT`.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// The two moves before a position: the opponent's last one, then our own
/// last one. None after a pass, or before the start of the search.
pub type Before = [Option<Played>; 2];

pub struct History {
    /// By side, from square and to square.
    alone: Box<[[[i16; 64]; 64]; 2]>,
    /// By the earlier move, then the move itself.
    after: Vec<[i16; PLAYED]>,
}

impl Default for History {
    fn default() -> History {
        History::new()
    }
}

impl History {
    pub fn new() -> History {
        History {
            alone: Box::new([[[0; 64]; 64]; 2]),
            after: vec![[0; PLAYED]; PLAYED],
        }
    }

    /// Forgets everything, for a new game.
    pub fn clear(&mut self) {
        *self = History::new();
    }

    /// How well the quiet move `mv` has done so far. Above zero is good,
    /// below zero is bad.
    pub fn score(&self, board: &Board, mv: Move, before: Before) -> i32 {
        let played = Played::new(board, mv).index();
        let side = board.side_to_move.index();
        let mut score = self.alone[side][mv.from().index()][mv.to().index()] as i32;
        for earlier in before.into_iter().flatten() {
            score += self.after[earlier.index()][played] as i32;
        }
        score
    }

    /// The quiet move `mv` caused a cutoff with `depth` plies left to
    /// search, after the quiet moves in `failed` hadn't.
    pub fn record(&mut self, board: &Board, mv: Move, failed: &[Move], before: Before, depth: i32) {
        let bonus = (BONUS * depth * depth).min(BONUS_MAX);
        self.add(board, mv, before, bonus);
        for &mv in failed {
            self.add(board, mv, before, -bonus);
        }
    }

    fn add(&mut self, board: &Board, mv: Move, before: Before, bonus: i32) {
        let played = Played::new(board, mv).index();
        let side = board.side_to_move.index();
        adjust(
            &mut self.alone[side][mv.from().index()][mv.to().index()],
            bonus,
        );
        for earlier in before.into_iter().flatten() {
            adjust(&mut self.after[earlier.index()][played], bonus);
        }
    }
}

/// Adds `bonus`, but less of it the closer the score already is to the
/// limit on that side. So it never gets past the limit, and what happened
/// lately counts for more than what happened long ago.
fn adjust(score: &mut i16, bonus: i32) {
    let old = *score as i32;
    *score = (old + bonus - old * bonus.abs() / LIMIT) as i16;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quiet(board: &Board, text: &str) -> Move {
        board.parse_move(text).unwrap()
    }

    #[test]
    fn learns_good_and_bad_moves() {
        let board = Board::startpos();
        let (good, bad) = (quiet(&board, "g1f3"), quiet(&board, "a2a3"));
        let mut history = History::new();
        history.record(&board, good, &[bad], [None; 2], 4);
        assert!(history.score(&board, good, [None; 2]) > 0);
        assert!(history.score(&board, bad, [None; 2]) < 0);
        assert_eq!(history.score(&board, quiet(&board, "b1c3"), [None; 2]), 0);
        history.clear();
        assert_eq!(history.score(&board, good, [None; 2]), 0);
    }

    #[test]
    fn a_good_reply_counts_most_after_the_same_move() {
        let start = Board::startpos();
        let e4 = Played::new(&start, quiet(&start, "e2e4"));
        let d4 = Played::new(&start, quiet(&start, "d2d4"));
        let mut board = start.clone();
        board.make_move(quiet(&start, "e2e4"));
        let reply = quiet(&board, "e7e5");
        let mut history = History::new();
        history.record(&board, reply, &[], [Some(e4), None], 4);
        let after_e4 = history.score(&board, reply, [Some(e4), None]);
        let after_d4 = history.score(&board, reply, [Some(d4), None]);
        assert!(after_e4 > after_d4 && after_d4 > 0);
        // The same move counts separately as a reply and as a follow-up.
        let follow_up = history.score(&board, reply, [None, Some(d4)]);
        assert_eq!(follow_up, after_d4);
    }

    #[test]
    fn scores_stay_within_the_limit() {
        let mut score = 0;
        for _ in 0..1_000 {
            adjust(&mut score, BONUS_MAX);
        }
        assert!(score > 15_000 && score as i32 <= LIMIT);
        // One bad result weighs more than usual now.
        let before = score;
        adjust(&mut score, -BONUS_MAX);
        assert!(before - score > BONUS_MAX as i16);
        for _ in 0..1_000 {
            adjust(&mut score, -BONUS_MAX);
        }
        assert!(score < -15_000 && score as i32 >= -LIMIT);
    }
}
