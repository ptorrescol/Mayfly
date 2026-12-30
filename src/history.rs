//! What the search remembers about moves: which ones turned out well, and
//! which ones didn't.
//!
//! A capture can be judged by what it wins, but a quiet move doesn't show
//! on its own whether it's any good. So the search keeps count. When a
//! quiet move causes a cutoff its score goes up, and the quiet moves tried
//! before it, which were a waste of time, go down.
//!
//! Every move is counted three times over:
//! - on its own, by the squares it goes from and to, and by whether the
//!   opponent attacks them: running away is different from walking into
//!   danger;
//! - as a reply to the opponent's last move;
//! - as a follow-up to our own last move.
//!
//! The last two are what makes it specific. A knight retreat is nothing
//! special in general, but it may well be the answer whenever a pawn has
//! just attacked that knight. All three scores added up are the guess.
//!
//! A move also gains when nothing works against it, though only as a reply
//! and as a follow-up. And all three gain or lose a little when the
//! evaluation right after the move is better or worse than before.
//!
//! The search uses it twice: to try the promising moves first, and to
//! decide how closely to look at the later ones.
//!
//! Captures get a simpler score of their own, by which piece takes what kind
//! of piece on which square. What a capture wins still counts most, but
//! between similar ones it shows which usually works.
//!
//! It is all kept from one move of the game to the next, because a good
//! reply is usually still good two plies later. In very fast games there
//! would hardly be time to learn it again. For the same reason a game
//! doesn't start from nothing, but from what usually worked in others.

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::moves::Move;
use crate::types::{Color, Square};

/// Scores stay between minus this and this.
const LIMIT: i32 = 16_384;

/// How much one cutoff counts: this for every ply of depth, less the
/// offset, up to the maximum. Deeper cutoffs save more work, so they count
/// for more.
const BONUS: i32 = 397;
const BONUS_OFFSET: i32 = 33;
const BONUS_MAX: i32 = 1_659;

/// How much a move counts for every 16 centipawns that it changes the
/// evaluation, up to the maximum. Not much, as that is only a first guess.
const GAIN_BONUS: i32 = 52;
const GAIN_BONUS_MAX: i32 = 412;

/// The same for the move as a reply and as a follow-up.
const GAIN_REPLY: i32 = 49;
const GAIN_REPLY_MAX: i32 = 354;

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

    /// Where the piece went.
    pub fn to(self) -> Square {
        Square::new((self.0 % 64) as u8)
    }

    /// Its number, below `COUNT`.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// The two moves before a position: the opponent's last one, then our own
/// last one. None after a pass, or before the start of the search.
pub type Before = [Option<Played>; 2];

pub struct History {
    /// By side, whether each square is attacked, from square and to square.
    alone: Box<[[[[i16; 64]; 64]; 4]; 2]>,
    /// By the earlier move, then the move itself.
    after: Vec<[i16; PLAYED]>,
    /// By the capture, then the kind of piece taken.
    captures: Vec<[i16; 6]>,
}

/// What the moves scored on average at the end of 1,000 games that Mayfly
/// played against itself, times 2.5: all of `alone`, then `after`, then
/// `captures`, in two bytes each.
static LEARNT: &[u8] = include_bytes!("history.bin");

/// The part of the history that matters in one position. Finding it takes
/// time, so that is done once for all the moves.
pub struct Here<'a> {
    /// As in `History`, for the side to move.
    pub alone: &'a [[[i16; 64]; 64]; 4],
    pub after: [&'a [i16; PLAYED]; 2],
    pub attacked: Bitboard,
}

/// Stands in when there is no earlier move.
static NOTHING: [i16; PLAYED] = [0; PLAYED];

impl Here<'_> {
    /// How well the quiet move `mv` has done so far. Above zero is good,
    /// below zero is bad.
    pub fn score(&self, board: &Board, mv: Move) -> i32 {
        let played = Played::new(board, mv).index();
        let alone = self.alone[danger(mv, self.attacked)][mv.from().index()][mv.to().index()];
        alone as i32 + self.after[0][played] as i32 + self.after[1][played] as i32
    }
}

impl Default for History {
    fn default() -> History {
        History::new()
    }
}

impl History {
    pub fn new() -> History {
        History {
            alone: Box::new([[[[0; 64]; 64]; 4]; 2]),
            after: vec![[0; PLAYED]; PLAYED],
            captures: vec![[0; 6]; PLAYED],
        }
    }

    /// To start a game with: what usually works in any game. A very fast one
    /// leaves little time to find that out.
    pub fn experienced() -> History {
        let mut history = History::new();
        let alone = history.alone.iter_mut().flatten().flatten().flatten();
        let after = history.after.iter_mut().flatten();
        let captures = history.captures.iter_mut().flatten();
        let scores = alone.chain(after).chain(captures);
        for (score, bytes) in scores.zip(LEARNT.as_chunks().0) {
            *score = i16::from_le_bytes(*bytes);
        }
        history
    }

    /// Call at the start of every search. The scores of moves on their own
    /// lose some of their weight, because the position has moved on.
    pub fn new_search(&mut self) {
        for score in self.alone.iter_mut().flatten().flatten().flatten() {
            *score = (*score as i32 * 3 / 4) as i16;
        }
    }

    /// The scores that count in the position `board`. `attacked` holds the
    /// squares the opponent attacks.
    pub fn here(&self, board: &Board, before: Before, attacked: Bitboard) -> Here<'_> {
        Here {
            alone: &self.alone[board.side_to_move.index()],
            after: before.map(|earlier| match earlier {
                Some(earlier) => &self.after[earlier.index()],
                None => &NOTHING,
            }),
            attacked,
        }
    }

    /// The same for a single move.
    pub fn score(&self, board: &Board, mv: Move, before: Before, attacked: Bitboard) -> i32 {
        self.here(board, before, attacked).score(board, mv)
    }

    /// The quiet move `mv` caused a cutoff with `depth` plies left to
    /// search, after the quiet moves in `failed` hadn't.
    pub fn record(
        &mut self,
        board: &Board,
        mv: Move,
        failed: &[Move],
        before: Before,
        attacked: Bitboard,
        depth: i32,
    ) {
        let bonus = bonus(depth);
        self.add(board, mv, before, attacked, bonus);
        for &mv in failed {
            self.add(board, mv, before, attacked, -bonus);
        }
    }

    fn add(&mut self, board: &Board, mv: Move, before: Before, attacked: Bitboard, bonus: i32) {
        let played = Played::new(board, mv).index();
        let side = board.side_to_move.index();
        adjust(
            &mut self.alone[side][danger(mv, attacked)][mv.from().index()][mv.to().index()],
            bonus,
        );
        for earlier in before.into_iter().flatten() {
            adjust(&mut self.after[earlier.index()][played], bonus);
        }
    }

    /// `side` played the quiet move `mv` after the moves in `before`, and its
    /// position got better by `gain` centipawns at first sight. `danger` is
    /// as in the function, and `played` is the same move.
    pub fn judge(
        &mut self,
        side: Color,
        mv: Move,
        danger: usize,
        played: Played,
        before: Before,
        gain: i32,
    ) {
        let bonus = (gain * GAIN_BONUS / 16).clamp(-GAIN_BONUS_MAX, GAIN_BONUS_MAX);
        let scores = &mut self.alone[side.index()][danger];
        adjust(&mut scores[mv.from().index()][mv.to().index()], bonus);
        let bonus = (gain * GAIN_REPLY / 16).clamp(-GAIN_REPLY_MAX, GAIN_REPLY_MAX);
        for earlier in before.into_iter().flatten() {
            adjust(&mut self.after[earlier.index()][played.index()], bonus);
        }
    }

    /// Nothing worked against the quiet move `last`, which came after `before`.
    pub fn praise(&mut self, last: Played, before: Before, depth: i32) {
        for earlier in before.into_iter().flatten() {
            adjust(
                &mut self.after[earlier.index()][last.index()],
                bonus(depth) / 2,
            );
        }
    }

    /// How well a capture like `mv` has done so far. Promotions without a
    /// capture count as taking a pawn.
    pub fn capture_score(&self, board: &Board, mv: Move) -> i32 {
        self.captures[Played::new(board, mv).index()][victim(board, mv)] as i32
    }

    /// The captures in `failed` didn't cause a cutoff, but `good` did, if
    /// that was a capture too.
    pub fn record_captures(
        &mut self,
        board: &Board,
        good: Option<Move>,
        failed: &[Move],
        depth: i32,
    ) {
        let bonus = bonus(depth);
        let moves = failed.iter().map(|&mv| (mv, -bonus));
        for (mv, bonus) in moves.chain(good.map(|mv| (mv, bonus))) {
            let played = Played::new(board, mv).index();
            adjust(&mut self.captures[played][victim(board, mv)], bonus);
        }
    }
}

/// How much a cutoff counts with `depth` plies left to search.
fn bonus(depth: i32) -> i32 {
    (BONUS * depth - BONUS_OFFSET).min(BONUS_MAX)
}

/// Whether `mv` starts from an attacked square, and whether it goes to one:
/// a number from 0 to 3.
pub fn danger(mv: Move, attacked: Bitboard) -> usize {
    attacked.contains(mv.from()) as usize * 2 + attacked.contains(mv.to()) as usize
}

/// The kind of piece that `mv` takes, as an index.
fn victim(board: &Board, mv: Move) -> usize {
    board
        .piece_on(mv.to())
        .map_or(0, |piece| piece.kind.index())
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
        history.record(&board, good, &[bad], [None; 2], Bitboard::EMPTY, 4);
        assert!(history.score(&board, good, [None; 2], Bitboard::EMPTY) > 0);
        assert!(history.score(&board, bad, [None; 2], Bitboard::EMPTY) < 0);
        assert_eq!(
            history.score(&board, quiet(&board, "b1c3"), [None; 2], Bitboard::EMPTY),
            0
        );
    }

    #[test]
    fn starts_with_what_usually_works() {
        assert_eq!(
            LEARNT.len(),
            2 * (2 * 4 * 64 * 64 + PLAYED * PLAYED + PLAYED * 6)
        );
        let history = History::experienced();
        let board = Board::startpos();
        let score = |mv| history.score(&board, quiet(&board, mv), [None; 2], Bitboard::EMPTY);
        assert!(score("g1f3") > score("f2f3"));
    }

    #[test]
    fn a_better_evaluation_counts_a_little() {
        let board = Board::startpos();
        let (up, down) = (quiet(&board, "g1f3"), quiet(&board, "a2a3"));
        let mut history = History::new();
        let earlier = [Some(Played::new(&board, down)), None];
        let mut judge = |mv, gain| {
            let played = Played::new(&board, mv);
            history.judge(Color::White, mv, 0, played, earlier, gain);
        };
        judge(up, 30);
        judge(down, -5_000);
        let score = |mv| history.score(&board, mv, [None; 2], Bitboard::EMPTY);
        assert_eq!(score(up), 30 * GAIN_BONUS / 16);
        assert_eq!(score(down), -GAIN_BONUS_MAX);
        let as_reply = history.score(&board, up, earlier, Bitboard::EMPTY);
        assert_eq!(as_reply, score(up) + 30 * GAIN_REPLY / 16);
    }

    #[test]
    fn fades_from_search_to_search() {
        let board = Board::startpos();
        let mv = quiet(&board, "g1f3");
        let mut history = History::new();
        history.record(&board, mv, &[], [None; 2], Bitboard::EMPTY, 4);
        let before = history.score(&board, mv, [None; 2], Bitboard::EMPTY);
        history.new_search();
        let after = history.score(&board, mv, [None; 2], Bitboard::EMPTY);
        assert!(0 < after && after < before);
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
        history.record(&board, reply, &[], [Some(e4), None], Bitboard::EMPTY, 4);
        let after_e4 = history.score(&board, reply, [Some(e4), None], Bitboard::EMPTY);
        let after_d4 = history.score(&board, reply, [Some(d4), None], Bitboard::EMPTY);
        assert!(after_e4 > after_d4 && after_d4 > 0);
        // The same move counts separately as a reply and as a follow-up.
        let follow_up = history.score(&board, reply, [None, Some(d4)], Bitboard::EMPTY);
        assert_eq!(follow_up, after_d4);
    }

    #[test]
    fn captures_have_their_own_scores() {
        let board = Board::from_fen("4k3/8/8/2n1q3/3P4/8/8/6K1 w - - 0 1").unwrap();
        let (good, bad) = (quiet(&board, "d4c5"), quiet(&board, "d4e5"));
        let mut history = History::new();
        history.record_captures(&board, Some(good), &[bad], 4);
        assert!(history.capture_score(&board, good) > 0);
        assert!(history.capture_score(&board, bad) < 0);
        assert_eq!(history.score(&board, good, [None; 2], Bitboard::EMPTY), 0);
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
