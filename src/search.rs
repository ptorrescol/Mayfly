//! Choosing a move: look a number of moves ahead and assume both sides
//! always play their best reply.
//!
//! Negamax: a position's score is always from the side to move's point
//! of view, so the score of a move for me is minus the score of the
//! position it leaves for you. One function then covers both sides.
//!
//! Alpha-beta: the same search, but it skips moves that can't change the
//! result. `alpha` is the score I'm already sure of, `beta` is the most
//! the opponent will allow me (they have a better option elsewhere).
//! As soon as one reply proves a move reaches `beta`, the opponent would
//! never let us get here, so the remaining moves don't need looking at.
//! The answer is exactly the one plain negamax gives, but far fewer
//! positions are visited.
//!
//! When the score turns out to be outside the window from `alpha` to
//! `beta`, it is only a limit: the real one is at least that far away. The
//! search returns the best limit it knows, not just "outside" (this is
//! called fail-soft). It costs nothing and says more: the table can answer
//! more questions later with "at least 300" than with "at least 20".
//!
//! Quiescence search: stopping dead at depth 0 and evaluating is
//! dangerous in the middle of an exchange. If the last move was QxP the
//! evaluation sees a pawn won, even when the queen is lost next move (the
//! "horizon effect"). So at depth 0 we keep searching, but only captures,
//! until the position is quiet and the evaluation can be trusted. Captures
//! that lose material (see `see`) are left out: nobody has to play them,
//! and there are a lot of them. So are captures that win too little to
//! matter. A side in check has to get out of it first, with any move.
//!
//! The evaluation is a small neural network (see `nnue`). Only when a side
//! has nothing but its king left do the handwritten rules take over (see
//! `eval`), because they know how to finish such an ending. The search
//! also notices in what kind of positions the network is usually wrong, and
//! corrects for it (see `correction`).
//!
//! Move ordering: alpha-beta gives the same answer whatever order the
//! moves are tried in, but it only prunes when a good move comes early.
//! With the best move first at every node it visits roughly the square
//! root of the positions plain negamax does. So before searching, each
//! move gets a guess at how good it is (see `order_score`), and the
//! moves are tried best guess first. Captures that lose material go
//! almost last. They aren't dropped, as one could be a good sacrifice.
//!
//! Iterative deepening: search depth 1, then 2, then 3, and so on until
//! the time runs out. Each depth takes several times longer than the one
//! before, so repeating the shallow ones costs little. In return there is
//! always a finished move ready to play, and the best move of one depth
//! is a very good first guess for the next.
//!
//! Aspiration windows: from one depth to the next the score usually hardly
//! changes. So each depth starts by assuming it will be close to the last
//! one, which is quicker to confirm than to find out from nothing. When it
//! turns out to be wrong, the search is repeated with a wider window.
//!
//! Draws: a game is drawn when a position comes up for the third time, or
//! after fifty moves each without a capture or pawn move. The search has
//! to know, or it would happily repeat moves while a queen up. So it keeps
//! the keys of all the positions leading to the one it's looking at.
//!
//! Transposition table: results are remembered by position (see `tt`).
//! If one comes up again and was searched at least as deep as needed now,
//! the stored score is the answer. If not, the best move from last time
//! is tried first. The table is kept between moves, so most of what was
//! found while thinking about the last move is still there.
//!
//! Even a result that isn't deep enough to be the answer is a better guess
//! than the evaluation at first sight, and is used in its place below.
//!
//! Null-move pruning: having the move is nearly always an advantage. So
//! if a side could pass and still be better off than the opponent will
//! allow, some real move will do at least as well, and the position can
//! be skipped. Finding that out is cheap, because the search after the
//! pass doesn't have to go as deep, even less so the further ahead the
//! side already is. Unlike alpha-beta this is a gamble:
//! in "zugzwang" every move makes things worse, and passing would be the
//! best one. That mostly happens in pawn endings, so there it's off.
//!
//! Principal variation search: with good ordering the first move is
//! usually the best one, and all the others only have to be shown to be
//! no better. That takes a "yes or no" search, with a window just one
//! point wide, which prunes more than one that works out the exact
//! score. When the answer is "better after all", the move is searched
//! again with the full window. The result is the same either way.
//!
//! Late move reductions: a move far down the list is probably not the best
//! one, so it is first searched less deeply than the rest. If it beats
//! alpha anyway, the guess was wrong and it gets the full depth after all.
//! This is a gamble like null-move pruning: a move that only turns out well
//! a few moves later can be missed. But the time saved lets the whole
//! search go deeper. How much less depends on many things: how late the
//! move comes, how deep the search is, whether we are improving, how the
//! move has done before (see `history`), whether some other move is
//! expected to settle the position anyway, and how often the opponent has
//! just had a good answer in similar positions.
//!
//! Reverse futility pruning: near the end of the search, a side that is
//! far ahead of what the opponent will allow is not going to lose all of
//! it in the few moves left. So the position is skipped right away. If one
//! of its pieces is attacked by something cheaper it has to be further
//! ahead, because the evaluation doesn't see that very well.
//!
//! Razoring: the opposite. Near the end of the search, a side that is far
//! behind can only be saved by winning something. If the capture search
//! finds nothing, neither will the rest.
//!
//! Improving: is the side to move better off than at its last turn? If so
//! things are going its way, and a good result is easier to believe. Some
//! of the rules above take that into account.
//!
//! Futility pruning is reverse futility pruning from the other side: near
//! the end of the search, a side that is far behind won't catch up with a
//! quiet move.
//! So only captures, promotions and checks are tried, plus the first move.
//!
//! Late move pruning: near the end of the search, once a number of
//! moves have been tried and none was good enough, the other quiet ones are
//! skipped.
//! They are sorted, so what is left are the least promising ones.
//!
//! Losing moves: a move that loses more material than it could reasonably
//! win back in the plies left is skipped (see `see`). The more depth there
//! is, the more it may lose. So a real sacrifice is still found, a little
//! later.
//!
//! Check extensions: a check has to be answered, and there are only a few
//! ways to. So a position in check is searched one ply deeper, which costs
//! little and keeps an attack from being cut off halfway.
//!
//! Singular extensions: sometimes one move is good and all the others are
//! clearly worse, such as the only way out of a threat or a sacrifice that
//! works. A lot depends on such a move, so it is searched one ply deeper.
//! To find out, the search looks at the position a second time without the
//! table's best move, about half as deep, and checks whether anything else
//! comes close. If nothing comes anywhere near, two plies are added. If
//! instead some other move also reaches beta, the position has two good
//! moves and is skipped. In between, the move is searched a little less
//! deeply, because it isn't the only one.
//!
//! Endgame tables: with only a few pieces left the result can be looked up
//! (see `tables`). Then there is nothing left to search.
//!
//! Pondering: while the opponent thinks, search the position after the
//! reply we expect. The clock doesn't count until they really play it
//! ("ponderhit"). The time limits then apply as if the search had been on
//! our own clock from the start, so if it has already had enough time the
//! answer comes at once. If they play something else, the search is thrown
//! away, but what it found is still in the table.

use std::sync::atomic::{self, AtomicBool, AtomicU64};
use std::sync::{Arc, LazyLock};
use std::thread;

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::correction::Correction;
use crate::eval::{self, PIECE_VALUES};
use crate::history::{self, Before, Here, History, Played};
use crate::movegen::{ByKind, KingDanger, Threats};
use crate::moves::{List, MAX_MOVES, Move, MoveList};
use crate::nnue::Accumulators;
use crate::see::{gains, loses_material};
use crate::tables::{self, Tables};
use crate::time::{Outlook, TimeBudget};
use crate::tt::{Bound, Entry, TranspositionTable};
use crate::types::{Color, PieceKind, Square};

/// Score for being checkmated right now. Mates further away are scored
/// a little closer to zero (one point per ply), so the engine goes for
/// the fastest mate and puts off being mated as long as it can.
pub const MATE: i32 = 30_000;

/// Bigger than any real score; used as the starting window.
const INFINITY: i32 = 32_000;

/// Any score this far from zero must be a mate (no position is worth
/// that much material).
pub(crate) const MATE_THRESHOLD: i32 = MATE - 1_000;

/// Score for a position that is won according to the endgame tables, minus
/// one point per ply like a mate. Any score this far from zero is certain.
const TABLE_WIN: i32 = MATE_THRESHOLD - 1;
pub(crate) const CERTAIN: i32 = TABLE_WIN - 1_000;

/// Deepest ply the killer table has room for. The main search never gets
/// near it, but it keeps the indexing safe.
const MAX_PLY: usize = 128;

/// Room for the longest line the main search can look at: every ply up to
/// twice the deepest iteration can be a check that adds one more.
const PLAYED_SIZE: usize = 4 * MAX_DEPTH as usize;

/// Lines are cut off at this ply. Only a very long series of checks gets
/// there, and it leaves room for what looks a few plies further.
const LAST_PLY: i32 = PLAYED_SIZE as i32 - 4;

/// Deepest iteration. Only positions with almost no moves get this far.
pub const MAX_DEPTH: u32 = 64;

/// The table doesn't know how close the fifty-move rule is, so from this
/// halfmove clock on its scores are not trusted.
const TT_MAX_CLOCK: u32 = 80;

/// Results from the endgame tables are kept as if they had been searched this
/// much deeper.
const TABLES_DEPTH: i32 = 6;

/// Null-move pruning starts this many plies above the leaves.
const NULL_MOVE_MIN_DEPTH: i32 = 2;

/// How much less deeply the position is searched after a pass: a fixed
/// part, more the deeper the search is, and one ply more for every so many
/// centipawns the side is ahead of what it needs.
const NULL_MOVE_BASE: f32 = 3.45;
const NULL_MOVE_PER_PLY: f32 = 0.341;
const NULL_MOVE_EVAL_DIVISOR: f32 = 168.0;
const NULL_MOVE_EVAL_MAX: f32 = 3.0;

/// With a piece attacked by something cheaper, passing is only tried when
/// the side is this far ahead of what it needs.
const NULL_MOVE_HANGING: i32 = 113;

/// Reverse futility pruning is used up to this many plies above the leaves.
const REVERSE_FUTILITY_MAX_DEPTH: i32 = 8;

/// How far ahead a side has to be for that, for every ply still to go.
const REVERSE_FUTILITY_MARGIN: i32 = 57;

/// How much further ahead when something cheaper attacks one of its pieces.
const REVERSE_FUTILITY_HANGING: i32 = 54;

/// Razoring is used up to this many plies above the leaves.
const RAZORING_MAX_DEPTH: i32 = 3;

/// How far behind a side has to be for that: a fixed part, and more for
/// every ply still to go.
const RAZORING_BASE: i32 = 107;
const RAZORING_MARGIN: i32 = 230;

/// Futility pruning is used for moves that would be searched up to this
/// deep.
const FUTILITY_MAX_DEPTH: i32 = 8;

/// How far behind a side has to be for that: a fixed part, more for every
/// ply the move would be searched, and a little for the move's history.
const FUTILITY_BASE: i32 = 8;
const FUTILITY_MARGIN: i32 = 38;
const FUTILITY_HISTORY_DIVISOR: i32 = 131;

/// Late move pruning is used up to this many plies above the leaves.
const LATE_MOVE_MAX_DEPTH: i32 = 8;

/// For that, this many moves plus so many times the depth squared are
/// looked at, divided by the last number when not improving.
const LATE_MOVE_BASE: f32 = 7.95;
const LATE_MOVE_DEPTH: f32 = 1.04;
const LATE_MOVE_NOT_IMPROVING: f32 = 1.80;

/// Up to this many plies above the leaves, moves that lose too much
/// material are skipped. Too much is this for quiet moves, times the
/// square of how deep the move would be searched, and this for captures,
/// for every ply still to go.
const EXCHANGE_MAX_DEPTH: i32 = 10;
const EXCHANGE_QUIET: i32 = 40;
const EXCHANGE_CAPTURE: i32 = 111;

/// The quiescence search skips a capture that would still leave the score
/// this far below alpha.
const CAPTURE_MARGIN: i32 = 160;

/// With two or more of its pieces attacked by something cheaper, a side
/// can't save them all. So standing pat then counts for this much less.
const TWO_HANGING: i32 = 89;

/// An even trade isn't tried either if the score is this far below alpha.
const EVEN_TRADE_MARGIN: i32 = 47;

/// It tries this many captures, and after that only the ones that take back
/// what the opponent has just moved.
const QUIESCENCE_MOVES: usize = 2;

/// A position without a best move in the table is searched one ply less
/// deep from this depth on.
const NO_MOVE_MIN_DEPTH: i32 = 4;

/// Reductions are added up in parts of a ply this small.
const PLY: i32 = 1024;

/// Late move reductions start this many plies above the leaves.
const LMR_MIN_DEPTH: i32 = 2;

/// The same for the moves of the position to play in, and how many of them
/// always get the full depth. A little more careful, so that short mates
/// are found at the depth they need.
const ROOT_LMR_MIN_DEPTH: i32 = 4;
const ROOT_LMR_FULL_MOVES: usize = 3;

/// The size of the reductions in plies, see `late_move_reduction`.
const LMR_QUIET_BASE: f32 = 0.87;
const LMR_QUIET_DIVISOR: f32 = 2.25;
const LMR_CAPTURE_DIVISOR: f32 = 3.3;

/// How much more, in parts of a `PLY`, when not improving.
const LMR_NOT_IMPROVING: i32 = 637;

/// How much less on the main line, and for moves that give check or get out of
/// it, all in parts of a `PLY`.
const LMR_MAIN_LINE: i32 = 1_554;
const LMR_CHECK: i32 = 254;

/// How much more for captures that lose material, and how much less for every
/// centipawn that the network's score is corrected by, up to a maximum.
const LMR_LOSING_CAPTURE: i32 = 643;
const LMR_DOUBT: i32 = 6;
const LMR_DOUBT_MAX: i32 = 684;

/// A quiet move with this history score is searched one ply deeper, one
/// with minus this one ply less deep, and in between in proportion.
const LMR_HISTORY: i32 = 9_844;
const LMR_CAPTURE_HISTORY: i32 = 7_467;

/// Less deep once the opponent had more good answers than this, here or in
/// the sister positions.
const LMR_CUTOFFS: i32 = 3;
const LMR_ANSWERED: i32 = 1_007;

/// Less deep where a move will probably refute the position anyway, and
/// deeper for a move that did so in a sister position.
const LMR_LIKELY_CUT: i32 = 838;
const LMR_KILLER: i32 = 905;

/// When a reduced search beats alpha, the full one goes a ply deeper than
/// planned if the score is this much above the best so far, and a ply less
/// deep if it isn't even this much above it.
const LMR_MUCH_BETTER: i32 = 66;
const LMR_HARDLY_BETTER: i32 = 8;

/// How many plies less deeply a position must have been searched to change
/// that afterwards, and by how much the last move must have made things
/// worse to look even less deeply.
const HINDSIGHT_DEEPER: i32 = 3;
const HINDSIGHT_LESS_DEEP: i32 = 2;
const HINDSIGHT_MARGIN: i32 = 142;

/// Singular extensions are used from this many plies above the leaves.
const SINGULAR_MIN_DEPTH: i32 = 6;

/// How much older, in plies, the table's score of the best move may be.
const SINGULAR_MAX_AGE: i32 = 3;

/// How much worse all the other moves have to be for every ply still to go,
/// in parts of 32 of a centipawn.
const SINGULAR_MARGIN: i32 = 42;

/// If they are even this much worse than that, two plies are added.
const SINGULAR_ALONE: i32 = 28;

/// From this depth on the search starts with a narrow window around the
/// last score.
const ASPIRATION_MIN_DEPTH: i32 = 4;

/// How far that window reaches to either side: a fixed part, and more the
/// further the score is from zero, because big scores change more. It
/// doubles each time the score falls outside, and beyond the maximum the
/// window is dropped.
const ASPIRATION_MARGIN: i32 = 15;
const ASPIRATION_SCORE_DIVISOR: i32 = 13;
const ASPIRATION_MARGIN_MAX: i32 = 400;

/// A score this much lower than at the last depth is a bad sign, and worth
/// extra time.
const SCORE_DROP: i32 = 33;

/// Taking back is only played quickly once this depth has confirmed it.
const RECAPTURE_MIN_DEPTH: u32 = 4;

/// How often to look at the clock, in nodes (a power of two). About half
/// a millisecond apart, and too rare to slow the search down.
const CLOCK_INTERVAL: u64 = 512;

#[derive(Debug, Clone, Copy)]
pub struct SearchResult {
    /// None only when the side to move has no legal moves.
    pub best_move: Option<Move>,
    /// From the side to move's point of view, in centipawns.
    pub score: i32,
    /// Deepest depth searched to the end.
    pub depth: u32,
    /// Positions visited, over all depths.
    pub nodes: u64,
}

/// When a search has to stop. Whatever comes first counts.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub depth: u32,
    pub nodes: Option<u64>,
    pub budget: Option<TimeBudget>,
    /// Where the opponent's last move captured something, if it did.
    pub captured_on: Option<Square>,
    /// Leave out everything that could miss a move: slow, for testing.
    pub exact: bool,
}

impl Limits {
    pub fn depth(depth: u32) -> Limits {
        Limits {
            depth,
            nodes: None,
            budget: None,
            captured_on: None,
            exact: false,
        }
    }
}

/// How another thread steers a running search.
#[derive(Debug, Default)]
pub struct Control {
    /// Set to end the search early.
    pub stop: AtomicBool,
    /// Set while it's the opponent's turn. Until it's cleared the time
    /// budget is ignored.
    pub pondering: AtomicBool,
}

impl Control {
    pub const fn new() -> Control {
        Control {
            stop: AtomicBool::new(false),
            pondering: AtomicBool::new(false),
        }
    }

    pub fn stopped(&self) -> bool {
        self.stop.load(atomic::Ordering::Relaxed)
    }

    pub fn pondering(&self) -> bool {
        self.pondering.load(atomic::Ordering::Relaxed)
    }
}

/// The most threads that can search together.
pub const MAX_THREADS: usize = 256;

/// What is kept from one search to the next, until a new game starts.
pub struct Memory {
    /// Shared by all the threads.
    pub table: TranspositionTable,
    /// One for each thread. The first is the one that plays the move.
    threads: Vec<Learnt>,
    /// The endgame tables, if there are any.
    pub tables: Option<Arc<Tables>>,
}

/// What a thread has learnt about moves and about the network's errors.
/// Each keeps its own, so that they don't wait for each other.
struct Learnt {
    history: History,
    correction: Correction,
}

impl Learnt {
    fn new() -> Learnt {
        Learnt {
            history: History::experienced(),
            correction: Correction::new(),
        }
    }
}

impl Memory {
    /// `megabytes` is the size of the transposition table.
    pub fn new(megabytes: usize) -> Memory {
        Memory {
            table: TranspositionTable::new(megabytes),
            threads: vec![Learnt::new()],
            tables: None,
        }
    }

    /// How many threads search together from now on.
    pub fn set_threads(&mut self, count: usize) {
        self.threads
            .resize_with(count.clamp(1, MAX_THREADS), Learnt::new);
    }

    /// Changes the size of the table, which empties it.
    pub fn set_table_size(&mut self, megabytes: usize) {
        // Give the old one back first, so that both never exist at once.
        self.table = TranspositionTable::new(1);
        self.table = TranspositionTable::new(megabytes);
    }

    /// Forgets everything, for a new game.
    pub fn clear(&mut self) {
        self.table.clear();
        for learnt in &mut self.threads {
            learnt.history = History::experienced();
            learnt.correction.clear();
        }
    }
}

/// What one search keeps track of while it runs.
struct SearchState<'a> {
    nodes: u64,
    killers: Killers,
    history: &'a mut History,
    correction: &'a mut Correction,
    /// A move the next call of `alpha_beta` has to leave out, to find out
    /// how good the others are. See singular extensions.
    excluded: Option<Move>,
    /// The move played at each ply of the line being searched, None for a
    /// pass.
    played: [Option<Played>; PLAYED_SIZE],
    tt: &'a TranspositionTable,
    limits: Limits,
    control: &'a Control,
    /// The endgame tables, if they are used in this search.
    tables: Option<&'a Tables>,
    /// The time spent pondering is already enough, so the move can be
    /// played as soon as it's our turn.
    enough: bool,
    /// Set when the search has to end. From then on every score is
    /// meaningless and all the calls just return.
    stopped: bool,
    /// Keys of the positions of the game, then of the line being
    /// searched. The root is at index `root`.
    keys: Vec<u64>,
    root: usize,
    /// The depth being searched now.
    root_depth: i32,
    /// Positions visited below each root move, over all depths.
    root_nodes: Vec<u64>,
    /// What the network keeps for each ply of the line being searched.
    accumulators: Accumulators,
    /// The same as in `played`, but only for quiet moves, with what the
    /// history needs to know about them.
    quiet: [Option<(Move, usize)>; PLAYED_SIZE],
    /// How many plies less deeply than planned each move of that line is
    /// being searched.
    reduced: [i32; PLAYED_SIZE],
    /// The best guess at the score at each ply of that line, before any
    /// move was tried. None in check.
    evals: [Option<i32>; PLAYED_SIZE],
    /// How many positions at each ply had a move that reached beta, since
    /// the search last entered the position two plies before.
    cutoffs: [i32; PLAYED_SIZE],
    /// Where to tell the first thread how many positions were visited, for
    /// the others.
    count: Option<&'a AtomicU64>,
}

/// When one side has only its king left, the handwritten evaluation knows
/// how to drive it to the edge. Everything else is for the network.
fn knows_the_mate(board: &Board) -> bool {
    Color::ALL.iter().any(|&c| board.color(c).count() == 1)
}

/// For searches that nobody is going to interrupt.
static UNDISTURBED: Control = Control::new();

impl<'a> SearchState<'a> {
    /// `earlier` holds the keys of the game's earlier positions, without
    /// the one being searched.
    fn new(
        board: &Board,
        earlier: &[u64],
        limits: Limits,
        tt: &'a TranspositionTable,
        learnt: &'a mut Learnt,
        control: &'a Control,
    ) -> SearchState<'a> {
        let mut keys = Vec::with_capacity(earlier.len() + MAX_PLY);
        keys.extend_from_slice(earlier);
        keys.push(board.hash());
        SearchState {
            nodes: 0,
            killers: [[None; 2]; MAX_PLY],
            history: &mut learnt.history,
            correction: &mut learnt.correction,
            excluded: None,
            played: [None; PLAYED_SIZE],
            tt,
            limits,
            control,
            tables: None,
            enough: false,
            stopped: false,
            keys,
            root: earlier.len(),
            root_depth: 0,
            root_nodes: Vec::new(),
            accumulators: Accumulators::new(board),
            quiet: [None; PLAYED_SIZE],
            reduced: [0; PLAYED_SIZE],
            evals: [None; PLAYED_SIZE],
            cutoffs: [0; PLAYED_SIZE],
            count: None,
        }
    }

    /// The static score of `board`, the position at `ply`.
    fn evaluate(&mut self, board: &Board, ply: i32) -> i32 {
        if knows_the_mate(board) {
            eval::evaluate(board)
        } else {
            self.accumulators.evaluate(ply, board)
        }
    }

    /// What to add to that score, see `correction`. The handwritten
    /// evaluation doesn't need it: that would only drown the small steps on
    /// the way to a mate.
    fn correct(&self, board: &Board, last: Option<Played>) -> i32 {
        if knows_the_mate(board) {
            0
        } else {
            self.correction.get(board, last)
        }
    }

    /// Whether the side to move at `ply` stands better than it did at its
    /// last turn, or the one before if it was in check then.
    fn improving(&self, ply: i32, eval: i32) -> bool {
        let earlier = [2, 4].into_iter().find_map(|back| {
            let ply = (ply as usize).checked_sub(back)?;
            self.evals[ply]
        });
        earlier.is_some_and(|earlier| eval > earlier)
    }

    /// The two moves that led to the position at `ply`.
    fn before(&self, ply: i32) -> Before {
        let ply = ply as usize;
        [1, 2].map(|back| ply.checked_sub(back).and_then(|p| self.played[p]))
    }

    /// Counts a node and now and then looks at the clock. Returns true
    /// if the search has to stop.
    fn visit(&mut self) -> bool {
        self.nodes += 1;
        if self.nodes.is_multiple_of(CLOCK_INTERVAL) {
            if self.control.stopped() || self.out_of_time() {
                self.stopped = true;
            }
            if let Some(count) = self.count {
                count.store(self.nodes, atomic::Ordering::Relaxed);
            }
        }
        if self.limits.nodes.is_some_and(|max| self.nodes >= max) {
            self.stopped = true;
        }
        self.stopped
    }

    fn out_of_time(&self) -> bool {
        self.limits
            .budget
            .is_some_and(|b| self.enough || b.out_of_time())
            && !self.control.pondering()
    }

    /// Notes down the position reached at `ply` and returns true if it
    /// is a draw by repetition.
    ///
    /// The rule asks for three times, but if a position comes back
    /// within the line being searched, twice is enough: whoever wanted
    /// to repeat can do so again. Positions from before that, which were
    /// really played, need the full three.
    fn repeats(&mut self, board: &Board, ply: i32) -> bool {
        let index = self.root + ply as usize;
        let key = board.hash();
        self.keys.truncate(index);
        self.keys.push(key);

        // Nothing from before the last capture or pawn move can return,
        // and only every second position has the same side to move. It
        // takes at least four plies to get back.
        let oldest = index.saturating_sub(board.halfmove_clock as usize);
        let mut before_root = 0;
        for i in (oldest..(index + 1).saturating_sub(4)).rev() {
            if !(index - i).is_multiple_of(2) || self.keys[i] != key {
                continue;
            }
            if i > self.root {
                return true;
            }
            before_root += 1;
            if before_root == 2 {
                return true;
            }
        }
        false
    }
}

/// The score of the position at `ply` according to the endgame tables, and
/// whether it is exact. A win may also be a mate, which is worth more.
///
/// The tables assume that the fifty-move clock starts now. Sooner or later
/// every line gets to a capture or a pawn move, so it's enough to ask then.
fn from_tables(board: &Board, ply: i32, state: &SearchState) -> Option<(i32, Bound)> {
    let tables = state.tables?;
    if board.halfmove_clock != 0 || !tables.cover(board) {
        return None;
    }
    Some(match tables.outcome(board)? {
        tables::WIN => (TABLE_WIN - ply, Bound::Lower),
        tables::LOSS => (-TABLE_WIN + ply, Bound::Upper),
        _ => (0, Bound::Exact),
    })
}

/// Fifty moves by each side without a capture or pawn move. Checkmate on
/// the last of them still wins, so check for that first.
fn fifty_moves(board: &Board) -> bool {
    board.halfmove_clock >= 100
}

/// Whether any position since the last capture or pawn move, with the one on
/// the board, has come up twice. `earlier` holds the keys before that one.
fn has_repeated(board: &Board, earlier: &[u64]) -> bool {
    let since = earlier.len().saturating_sub(board.halfmove_clock as usize);
    let mut keys = earlier[since..].to_vec();
    keys.push(board.hash());
    keys.sort_unstable();
    !keys.is_sorted_by(|a, b| a < b)
}

/// Best move at exactly `depth` plies, however long it takes.
pub fn search(board: &Board, depth: u32) -> SearchResult {
    let mut memory = Memory::new(1);
    deepen(
        board,
        &[],
        Limits::depth(depth),
        &mut memory,
        &UNDISTURBED,
        |_| {},
    )
}

/// Best move that can be found within `budget`, looking at most
/// `max_depth` plies ahead.
pub fn search_timed(board: &Board, max_depth: u32, budget: TimeBudget) -> SearchResult {
    let limits = Limits {
        budget: Some(budget),
        ..Limits::depth(max_depth)
    };
    let mut memory = Memory::new(1);
    deepen(board, &[], limits, &mut memory, &UNDISTURBED, |_| {})
}

/// Searches depth 1, 2, 3... and returns the result of the last depth
/// that was finished.
///
/// `earlier` holds the keys of the positions played before this one, to
/// recognise repetitions. `memory` is what earlier searches found, or an
/// empty one. `control` is looked at a few times per millisecond. `report`
/// is called after every depth.
///
/// With several threads they all search the same position at once. What
/// keeps them from doing the same work is the shared table: when one gets to
/// a position that another has finished, the answer is already there. And
/// because they never run at quite the same speed, they soon look at
/// different moves. The first thread watches the clock and has the final
/// word on the move. The others only stop when it does.
pub fn deepen(
    board: &Board,
    earlier: &[u64],
    limits: Limits,
    memory: &mut Memory,
    control: &Control,
    mut report: impl FnMut(&SearchResult),
) -> SearchResult {
    let mut moves = board.legal_moves();
    if moves.is_empty() {
        return no_moves(board);
    }
    memory.table.new_search();
    for learnt in &mut memory.threads {
        learnt.history.new_search();
    }
    let table = &memory.table;
    let mut tables = memory.tables.as_deref();
    // If the endgame tables know this position, only look at the moves that
    // keep the result. From there on every win looks the same to the tables,
    // but the search can tell which one is closer.
    if let Some(known) = tables
        && let Some(best) = known.best_moves(board, has_repeated(board, earlier))
    {
        moves.retain(|mv| best.contains(&mv));
        tables = None;
    }
    let (first, helpers) = memory.threads.split_first_mut().unwrap();
    if helpers.is_empty() {
        let mut state = SearchState::new(board, earlier, limits, table, first, control);
        state.tables = tables;
        return deepen_alone(board, &moves, state, report);
    }

    let helping = Control::new();
    let helped: Vec<AtomicU64> = helpers.iter().map(|_| AtomicU64::new(0)).collect();
    let with_helpers = |mut result: SearchResult| {
        let extra: u64 = helped
            .iter()
            .map(|n| n.load(atomic::Ordering::Relaxed))
            .sum();
        result.nodes += extra;
        result
    };
    thread::scope(|scope| {
        for (learnt, count) in helpers.iter_mut().zip(&helped) {
            let (moves, helping) = (&moves, &helping);
            scope.spawn(move || {
                let limits = Limits {
                    exact: limits.exact,
                    ..Limits::depth(MAX_DEPTH)
                };
                let mut state = SearchState::new(board, earlier, limits, table, learnt, helping);
                state.tables = tables;
                state.count = Some(count);
                deepen_alone(board, moves, state, |_| {});
            });
        }
        let mut state = SearchState::new(board, earlier, limits, table, first, control);
        state.tables = tables;
        let result = deepen_alone(board, &moves, state, |r| report(&with_helpers(*r)));
        helping.stop.store(true, atomic::Ordering::Relaxed);
        with_helpers(result)
    })
}

/// What a single thread does.
fn deepen_alone(
    board: &Board,
    moves: &[Move],
    mut state: SearchState,
    mut report: impl FnMut(&SearchResult),
) -> SearchResult {
    let (limits, control) = (state.limits, state.control);

    // The search for the last move usually has a good guess already. If
    // not even depth 1 gets anywhere, that or any other legal move beats
    // losing on time.
    let index = state
        .tt
        .get(board.hash(), 0)
        .and_then(|entry| entry.best_move)
        .and_then(|mv| moves.iter().position(|&m| m == mv))
        .unwrap_or(0);
    let mut best = RootBest { index, score: 0 };
    let mut finished = 0;
    state.root_nodes = vec![0; moves.len()];
    // So that the positions two plies later know whether they are improving.
    if !board.in_check() {
        let network = state.evaluate(board, 0);
        state.evals[0] = Some(network + state.correction.get(board, None));
    }
    let mut stable_depths = 0;
    let mut always_best = true;
    for depth in 1..=limits.depth.clamp(1, MAX_DEPTH) {
        state.root_depth = depth as i32;
        let found = search_root(board, moves, best, depth as i32, &mut state);
        if state.stopped {
            // The best move of the last depth is tried first, so anything
            // found in an unfinished one is at least as good.
            if let Some(found) = found {
                best = found;
            }
            break;
        }
        let previous_best = best;
        if let Some(found) = found {
            best = found;
        }
        if best.index == previous_best.index {
            stable_depths += 1;
        } else {
            stable_depths = 0;
            always_best &= depth == 1;
        }
        finished = depth;
        report(&SearchResult {
            best_move: Some(moves[best.index]),
            score: best.score,
            depth,
            nodes: state.nodes,
        });

        // A forced mate won't get any faster by looking deeper: all the
        // shorter ones have been ruled out already. That is, unless the
        // mate came from the table and is longer than this depth.
        if mate_in(best.score).is_some() && MATE - best.score.abs() <= depth as i32 {
            break;
        }
        if let Some(budget) = &limits.budget {
            // With only one legal move there is nothing to think about.
            let mv = moves[best.index];
            let outlook = Outlook {
                stable_depths,
                effort: state.root_nodes[best.index] * 100 / state.nodes,
                score_dropped: depth > 1 && best.score <= previous_best.score - SCORE_DROP,
                recapture: always_best
                    && depth >= RECAPTURE_MIN_DEPTH
                    && mv.is_capture()
                    && limits.captured_on == Some(mv.to()),
            };
            if moves.len() == 1 || !budget.allows_next_depth(outlook) {
                state.enough = true;
                if !control.pondering() {
                    break;
                }
            }
        }
    }
    SearchResult {
        best_move: Some(moves[best.index]),
        score: best.score,
        depth: finished,
        nodes: state.nodes,
    }
}

/// The best root move so far, as an index into the generated moves.
#[derive(Clone, Copy)]
struct RootBest {
    index: usize,
    score: i32,
}

/// Tries every root move at one depth, starting with the best move of the
/// previous depth, `last`. The others follow in the order of how much work
/// they were so far: a move that was hard to refute is the likeliest to
/// turn out best after all.
///
/// The score usually changes little from one depth to the next. So the
/// search starts with a narrow window around the last one, which prunes
/// more (an "aspiration window"). If the score falls outside, the window is
/// widened on that side and the search repeated.
///
/// If the search is stopped halfway this is the best move so far, or None
/// if none was better than the window's lower end.
fn search_root(
    board: &Board,
    moves: &[Move],
    last: RootBest,
    depth: i32,
    state: &mut SearchState,
) -> Option<RootBest> {
    let mut order: Vec<usize> = (0..moves.len()).filter(|&i| i != last.index).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(state.root_nodes[i]));
    order.insert(0, last.index);

    let (mut low, mut high) = (-INFINITY, INFINITY);
    let mut margin = ASPIRATION_MARGIN + last.score.abs() / ASPIRATION_SCORE_DIVISOR;
    if !state.limits.exact && depth >= ASPIRATION_MIN_DEPTH {
        low = (last.score - margin).max(-INFINITY);
        high = (last.score + margin).min(INFINITY);
    }
    let mut kept = None;
    loop {
        let (best, top) = search_root_moves(board, moves, &order, depth, low, high, state);
        kept = best.or(kept);
        if state.stopped {
            return kept;
        }
        match best {
            None => low = (top.min(low) - margin).max(-INFINITY),
            Some(best) if best.score >= high && high < INFINITY => {
                high = (best.score + margin).min(INFINITY);
                order.retain(|&i| i != best.index);
                order.insert(0, best.index);
            }
            Some(_) => return best,
        }
        margin *= 2;
        if margin > ASPIRATION_MARGIN_MAX {
            (low, high) = (-INFINITY, INFINITY);
        }
    }
}

/// Searches the root moves in the given order with the window from `alpha`
/// to `beta`. Returns the best move, if any beat alpha, and the highest
/// score seen.
fn search_root_moves(
    board: &Board,
    moves: &[Move],
    order: &[usize],
    depth: i32,
    mut alpha: i32,
    beta: i32,
    state: &mut SearchState,
) -> (Option<RootBest>, i32) {
    state.nodes += 1;
    let in_check = board.in_check();
    state.cutoffs[2] = 0;
    let attacked = board.attacked_by(board.side_to_move.flip());
    let mut best = None;
    let mut top = -INFINITY;
    for (i, &index) in order.iter().enumerate() {
        let mv = moves[index];
        let nodes_before = state.nodes;
        let mut next = board.clone();
        next.make_move(mv);
        state.accumulators.make_move(0, board, mv);
        state.played[0] = Some(Played::new(board, mv));
        state.quiet[0] = is_quiet(mv).then(|| (mv, history::danger(mv, attacked)));
        // After the first move, ask only whether this one is better, and
        // if it comes late, start with a less deep search. See principal
        // variation search and late move reductions at the top of the file.
        let mut full_depth = i > 0;
        let mut score = -INFINITY;
        if !state.limits.exact
            && depth >= ROOT_LMR_MIN_DEPTH
            && i >= ROOT_LMR_FULL_MOVES
            && is_quiet(mv)
            && !in_check
        {
            let reduction = (late_move_reduction(depth, i + 1, true) / PLY - 1).max(0);
            let reduced = (depth - 1 - reduction).max(1);
            score = -alpha_beta(&next, reduced, -alpha - 1, -alpha, 1, true, state);
            full_depth = score > alpha && reduction > 0;
        }
        if full_depth && !state.stopped {
            score = -alpha_beta(&next, depth - 1, -alpha - 1, -alpha, 1, true, state);
        }
        if i == 0 || (score > alpha && !state.stopped) {
            score = -alpha_beta(&next, depth - 1, -beta, -alpha, 1, false, state);
        }
        if state.stopped {
            break;
        }
        state.root_nodes[index] += state.nodes - nodes_before;
        top = top.max(score);
        if score > alpha {
            alpha = score;
            best = Some(RootBest { index, score });
            if score >= beta {
                break;
            }
        }
    }
    (best, top)
}

/// The result when the game is already over: checkmate or stalemate.
fn no_moves(board: &Board) -> SearchResult {
    SearchResult {
        best_move: None,
        score: if board.in_check() { -MATE } else { 0 },
        depth: 0,
        nodes: 1,
    }
}

/// The same search without pruning. Much slower; it's kept so the tests
/// can check that alpha-beta gives the same answer.
pub fn search_negamax(board: &Board, depth: u32) -> SearchResult {
    let moves = board.legal_moves();
    if moves.is_empty() {
        return no_moves(board);
    }
    // Has to be there, but isn't used.
    let mut memory = Memory::new(1);
    let limits = Limits {
        exact: true,
        ..Limits::depth(depth)
    };
    let mut state = SearchState::new(
        board,
        &[],
        limits,
        &memory.table,
        &mut memory.threads[0],
        &UNDISTURBED,
    );
    state.nodes += 1;
    let depth = depth.max(1);
    let mut best = RootBest {
        index: 0,
        score: -INFINITY,
    };
    for (index, &mv) in moves.iter().enumerate() {
        let mut next = board.clone();
        next.make_move(mv);
        state.accumulators.make_move(0, board, mv);
        let score = -negamax(&next, depth - 1, 1, &mut state);
        // Strictly greater: on a tie the earlier move stays.
        if score > best.score {
            best = RootBest { index, score };
        }
    }
    SearchResult {
        best_move: Some(moves[best.index]),
        score: best.score,
        depth,
        nodes: state.nodes,
    }
}

/// Plain negamax. `ply` is how many moves we are from the root, used to
/// score nearer mates higher.
fn negamax(board: &Board, depth: u32, ply: i32, state: &mut SearchState) -> i32 {
    if depth == 0 {
        // Same capture search as alpha-beta uses, with a window that
        // cuts nothing off, so the two searches still agree exactly.
        return quiescence(
            board,
            &board.king_danger(),
            -INFINITY,
            INFINITY,
            ply,
            None,
            state,
        );
    }
    state.nodes += 1;
    if state.repeats(board, ply) {
        return 0;
    }
    let moves = board.legal_moves();
    if moves.is_empty() {
        return if board.in_check() { -MATE + ply } else { 0 };
    }
    if fifty_moves(board) {
        return 0;
    }

    let mut best = -INFINITY;
    for &mv in &moves {
        let mut next = board.clone();
        next.make_move(mv);
        state.accumulators.make_move(ply, board, mv);
        let score = -negamax(&next, depth - 1, ply + 1, state);
        best = best.max(score);
    }
    best
}

/// Negamax with alpha-beta pruning. Inside the window from `alpha` to
/// `beta` the returned score is exact, which is all the parent needs. A
/// score of alpha or less means "at most this", one of beta or more "at
/// least this".
///
/// `likely_cut` says that one of the moves is expected to reach beta. That
/// is so for the replies to a move that isn't the best one, because one of
/// them should show why not.
fn alpha_beta(
    board: &Board,
    mut depth: i32,
    mut alpha: i32,
    mut beta: i32,
    ply: i32,
    likely_cut: bool,
    state: &mut SearchState,
) -> i32 {
    // With a move left out the result isn't the position's real score. So
    // then nothing is looked up or stored, and nothing is skipped early.
    let excluded = state.excluded.take();
    let whole = excluded.is_none();

    // Check extension, see the top of the file. Only up to twice the depth
    // of this search, or a long series of checks would never end.
    let danger = &board.king_danger();
    let in_check = danger.in_check;
    let exact = state.limits.exact;
    if in_check && !exact && whole && ply < 2 * state.root_depth {
        depth += 1;
    }
    if depth <= 0 {
        return quiescence(board, danger, alpha, beta, ply, None, state);
    }
    if state.visit() {
        return 0;
    }
    if state.repeats(board, ply) {
        return 0;
    }
    if ply >= LAST_PLY {
        return state.evaluate(board, ply);
    }

    // The worst that can happen is being mated right here, the best is to
    // mate with the next move. If a shorter mate has been found elsewhere,
    // there is nothing left to look for.
    alpha = alpha.max(-MATE + ply);
    beta = beta.min(MATE - ply - 1);
    if alpha >= beta {
        return alpha;
    }

    // Most positions are only asked a yes or no question, with a window one
    // point wide. The few others are on the line both sides would play as
    // far as we know, and there the exact score matters.
    let main_line = beta - alpha > 1;

    // Ask the table only after the repetition check, because it doesn't
    // know how the position was reached. For the same reason its scores
    // aren't used right after the root: the opponent's reply could repeat
    // a position of the game, and that has to be looked at. On the main
    // line they aren't used either, so that it is always searched in full.
    let key = state.keys[state.root + ply as usize];
    let known = state.tt.get(key, ply);
    if let Some(entry) = known
        && ply > 1
        && whole
        && !main_line
        && board.halfmove_clock < TT_MAX_CLOCK
        && let Some(score) = entry.cutoff(depth, alpha, beta)
    {
        return score;
    }
    let first = known.and_then(|entry| entry.best_move);
    let mut known_eval = known.and_then(|entry| entry.eval);

    // Many positions are settled before the first move is tried. So for now
    // only find out whether there is one, which is much quicker than
    // listing them all.
    if !board.has_legal_move(danger) {
        return if in_check { -MATE + ply } else { 0 };
    }
    if fifty_moves(board) {
        return 0;
    }

    // With only a few pieces left the result may be known.
    if whole && let Some((score, bound)) = from_tables(board, ply, state) {
        let entry = Entry {
            best_move: None,
            score,
            depth: depth + TABLES_DEPTH,
            bound,
            eval: known_eval,
        };
        state.tt.put(key, ply, entry);
        return score;
    }

    // In check the evaluation says little, so there it isn't used. A score
    // in the table comes from a search, even if not one deep enough to be
    // the answer. So it is the better guess, unless it is only a limit on
    // the wrong side: "at least 50" doesn't say anything against 80.
    let network = if in_check {
        -INFINITY
    } else {
        *known_eval.get_or_insert_with(|| {
            let eval = state.evaluate(board, ply);
            state.tt.put_eval(key, eval);
            eval
        })
    };
    let last = state.before(ply)[0];
    let eval = network + state.correct(board, last);
    let likely = match known {
        Some(entry) if !in_check && !is_certain(entry.score) => entry.refine(eval),
        _ => eval,
    };

    state.evals[ply as usize] = (!in_check).then_some(likely);
    let estimate = Estimate {
        network,
        at_first: eval,
        likely,
        improving: !in_check && state.improving(ply, eval),
        likely_cut,
    };

    // Did the opponent's quiet move make its position better or worse? That
    // is known before any search, so its history can learn from it already.
    let earlier = state.evals[ply as usize - 1];
    if !exact
        && whole
        && !in_check
        && let Some(earlier) = earlier
        && let Some((mv, danger)) = state.quiet[ply as usize - 1]
        && let Some(played) = last
    {
        let side = board.side_to_move.flip();
        let before = state.before(ply - 1);
        let gain = -eval - earlier;
        state.history.judge(side, mv, danger, played, before, gain);
    }

    // The move that led here was searched less deeply than planned, because
    // it didn't look promising. Now the evaluation can tell whether that was
    // right. If the position did not get worse for the opponent, look a ply
    // deeper again, and if it got much worse, a ply less deep.
    let reduced = state.reduced[ply as usize - 1];
    if !exact
        && whole
        && !in_check
        && let Some(earlier) = earlier
    {
        if reduced >= HINDSIGHT_DEEPER && eval <= -earlier {
            depth += 1;
        } else if reduced >= HINDSIGHT_LESS_DEEP && eval + earlier > HINDSIGHT_MARGIN {
            depth -= 1;
        }
    }

    let mut clues = Clues::default();
    if !exact
        && whole
        && !main_line
        && !in_check
        && !is_certain(beta)
        && board.has_pieces(board.side_to_move)
        && let Some(score) =
            settle_early(board, danger, depth, beta, ply, estimate, &mut clues, state)
    {
        return score;
    }
    if state.stopped {
        return 0;
    }

    // Without a best move from the table the order is mostly guesswork. So
    // look less deeply now. If the position comes up again there will be
    // one.
    if !exact && whole && first.is_none() && depth >= NO_MOVE_MIN_DEPTH && (main_line || likely_cut)
    {
        depth -= 1;
    }

    if let Some(mv) = first {
        state.tt.prefetch(board.likely_hash_after(mv));
    }
    let mut moves = board.legal_moves_in(danger);
    let ply_index = (ply as usize).min(MAX_PLY - 1);
    let killers = state.killers[ply_index];
    let before = state.before(ply);
    let threats = clues
        .threats
        .unwrap_or_else(|| board.threats_by(board.side_to_move.flip()));
    let attacked = threats.attacked;
    let here = state.history.here(board, before, attacked);
    let attacking = board.attacking_squares(&threats);
    let mut scores = List::new();
    for &mv in &moves {
        let score = if first == Some(mv) {
            TABLE_MOVE
        } else {
            let score = order_score(board, mv, killers, state.history, &here, &threats);
            if is_quiet(mv) && score < KILLER_2 {
                let attacks = attack(board, mv, &attacking) + score;
                attacks + (clues.target == Some(mv.from())) as i32 * LOST_BY_PASSING
            } else {
                score
            }
        };
        scores.push(score);
    }

    // In pawn endings having to move can cost everything, so there every
    // move is looked at.
    let may_skip = !exact && board.has_pieces(board.side_to_move);
    // The moves searched so far, to mark them down if a later one is
    // the one that works.
    let mut failed = MoveList::new();
    let mut failed_captures = MoveList::new();

    state.cutoffs[ply as usize + 2] = 0;
    let check_squares = board.check_squares();
    let old_alpha = alpha;
    let mut best = -INFINITY;
    let mut best_move = None;
    // How many moves have been looked at, with this one.
    let mut count = 0;
    let mut next_move = 0;
    while next_move < moves.len() {
        let i = next_move;
        next_move += 1;
        let mv = pick_best(&mut moves, &mut scores, i);
        if excluded == Some(mv) {
            continue;
        }
        count += 1;
        let quiet = is_quiet(mv);
        let quiet_check = quiet && board.quiet_move_checks(mv, &check_squares);
        let history = if quiet {
            if scores[i] < KILLER_2 {
                scores[i]
            } else {
                state.history.score(board, mv, before, attacked)
            }
        } else {
            0
        };
        // Decide what to skip before playing the move: most quiet moves
        // near the end of the search go no further than this. But as long
        // as every move so far gets us mated, skip nothing. See late move
        // pruning, futility, and losing moves at the top of the file.
        let usual_reduction = late_move_reduction(depth, count as usize, quiet);
        if may_skip && count > 1 && best > -CERTAIN {
            // About how deep the move would be searched.
            let left = (depth - 1 - usual_reduction / PLY).max(0);
            if quiet && !in_check {
                let mut limit = LATE_MOVE_BASE + LATE_MOVE_DEPTH * (depth * depth) as f32;
                if !estimate.improving {
                    limit /= LATE_MOVE_NOT_IMPROVING;
                }
                let limit = limit as i32;
                let hope = eval
                    + FUTILITY_BASE
                    + FUTILITY_MARGIN * left
                    + history / FUTILITY_HISTORY_DIVISOR;
                let late = depth <= LATE_MOVE_MAX_DEPTH && count > limit;
                let futile = left <= FUTILITY_MAX_DEPTH && hope <= alpha;
                if !quiet_check && (late || futile) {
                    // The other quiet moves have a worse history, so the
                    // same goes for them. Don't even sort them.
                    if scores[i] < KILLER_2 {
                        let checks = |mv| board.quiet_move_checks(mv, &check_squares);
                        let keep = |mv| !is_quiet(mv) || checks(mv);
                        count += drop_moves(&mut moves, &mut scores, next_move, keep);
                    }
                    continue;
                }
            }
            state.tt.prefetch(board.likely_hash_after(mv));
            let may_lose = if quiet {
                EXCHANGE_QUIET * left * left
            } else {
                EXCHANGE_CAPTURE * depth
            };
            if depth <= EXCHANGE_MAX_DEPTH && !gains(board, mv, -may_lose) {
                continue;
            }
        }
        // Singular extension, see the top of the file. The limit on the
        // ply is the same as for checks, and in check the depth has been
        // extended already.
        let mut move_depth = depth - 1;
        if !exact
            && whole
            && !in_check
            && first == Some(mv)
            && depth >= SINGULAR_MIN_DEPTH
            && ply < 2 * state.root_depth
            && let Some(entry) = known
            && entry.bound != Bound::Upper
            && entry.depth + SINGULAR_MAX_AGE >= depth
            && !is_certain(entry.score)
        {
            let target = entry.score - SINGULAR_MARGIN * depth / 32;
            state.excluded = Some(mv);
            let half = (depth - 1) / 2;
            let others = alpha_beta(board, half, target - 1, target, ply, likely_cut, state);
            if state.stopped {
                return 0;
            }
            if others < target {
                let alone = !main_line && others < target - SINGULAR_ALONE;
                move_depth += 1 + alone as i32;
            } else if others >= beta && !main_line {
                return others;
            } else if entry.score >= beta {
                // Not the only good move, but probably good enough.
                move_depth -= 2;
            } else if likely_cut {
                move_depth -= 1;
            }
        }
        state.tt.prefetch(board.likely_hash_after(mv));
        let mut next = board.clone();
        next.make_move(mv);
        state.accumulators.make_move(ply, board, mv);
        state.played[ply as usize] = Some(Played::new(board, mv));
        state.quiet[ply as usize] = quiet.then(|| (mv, history::danger(mv, attacked)));
        // The child's window is ours flipped round: what is good for us
        // is bad for them. After the first move, start by asking only
        // whether this one beats alpha.
        let mut full_depth = count > 1;
        let mut score = -INFINITY;
        if !exact && depth >= LMR_MIN_DEPTH && count > 1 + main_line as i32 {
            let mut reduction = usual_reduction;
            // Where the network is often wrong, look a little closer.
            let doubt = state.correct(board, last).abs();
            reduction -= (doubt * LMR_DOUBT).min(LMR_DOUBT_MAX);
            if !estimate.improving {
                reduction += LMR_NOT_IMPROVING;
            }
            if main_line {
                reduction -= LMR_MAIN_LINE;
            }
            if likely_cut {
                reduction += LMR_LIKELY_CUT;
            }
            // Our moves here and in sister positions keep being answered.
            if state.cutoffs[ply as usize + 1] > LMR_CUTOFFS {
                reduction += LMR_ANSWERED;
            }
            // Moves that give check or get out of it are forcing, and
            // killers have proved themselves.
            if quiet_check || in_check {
                reduction -= LMR_CHECK;
            }
            // If the table expects a capture, something is hanging, and a
            // quiet move probably misses the point.
            if quiet && first.is_some_and(|mv| !is_quiet(mv)) {
                reduction += PLY;
            }
            if quiet {
                reduction -= history * PLY / LMR_HISTORY;
                if scores[i] >= KILLER_2 {
                    reduction -= LMR_KILLER;
                }
            } else {
                if scores[i] < 0 {
                    reduction += LMR_LOSING_CAPTURE;
                }
                let history = state.history.capture_score(board, mv);
                reduction -= history * PLY / LMR_CAPTURE_HISTORY;
            }
            let reduced = (move_depth - reduction / PLY).clamp(1, move_depth.max(1));
            state.reduced[ply as usize] = move_depth - reduced;
            score = -alpha_beta(&next, reduced, -alpha - 1, -alpha, ply + 1, true, state);
            state.reduced[ply as usize] = 0;
            full_depth = score > alpha && reduced < move_depth && !state.stopped;
            if full_depth {
                // Much better than anything so far is worth a closer look,
                // hardly better isn't worth all of it.
                move_depth += (score > best + LMR_MUCH_BETTER) as i32;
                move_depth -= (score < best + LMR_HARDLY_BETTER) as i32;
                full_depth = reduced < move_depth;
            }
        }
        if full_depth {
            let cut = !likely_cut;
            score = -alpha_beta(&next, move_depth, -alpha - 1, -alpha, ply + 1, cut, state);
        }
        // It does, but by how much? Off the main line that doesn't matter.
        if count == 1 || (main_line && score > alpha && !state.stopped) {
            let cut = !main_line && !likely_cut;
            score = -alpha_beta(&next, move_depth, -beta, -alpha, ply + 1, cut, state);
        }
        if state.stopped {
            return 0;
        }
        if score > best {
            best = score;
            if score > alpha {
                alpha = score;
                best_move = Some(mv);
                if score >= beta {
                    state.cutoffs[ply as usize] += 1;
                    // Cutoff: this move is already too good, the opponent
                    // will avoid this position. No need to try the others.
                    break;
                }
            }
        }
        if quiet {
            failed.push(mv);
        } else {
            failed_captures.push(mv);
        }
    }
    if count == 0 {
        // The only legal move was the one left out.
        return alpha;
    }

    // A move that was too good is worth remembering: it will probably be
    // good in other positions too.
    if best >= beta
        && let Some(mv) = best_move
    {
        if is_quiet(mv) {
            remember_killer(&mut state.killers[ply_index], mv);
            state
                .history
                .record(board, mv, &failed, before, attacked, depth);
        }
        let good = (!is_quiet(mv)).then_some(mv);
        state
            .history
            .record_captures(board, good, &failed_captures, depth);
    }
    // Nothing works here, so the move that led here was a good one. Only
    // quiet moves are judged by these scores.
    if best <= old_alpha && whole && !exact {
        let [last, _] = before;
        if let Some(last) = last
            && state.quiet[ply as usize - 1].is_some()
        {
            state.history.praise(last, state.before(ply - 1), depth);
        }
    }
    if whole {
        let bound = bound(best, old_alpha, beta);
        // The network can only judge quiet positions, so it isn't to blame
        // when a capture changes everything. And a limit only shows an
        // error if the evaluation is on the wrong side of it.
        let wrong = match bound {
            Bound::Lower => best > eval,
            Bound::Upper => best < eval,
            _ => true,
        };
        if wrong && !exact && !in_check && !is_certain(best) && best_move.is_none_or(is_quiet) {
            state.correction.learn(board, last, best - eval, depth);
        }
        let entry = Entry {
            best_move,
            score: best,
            depth,
            bound,
            eval: known_eval,
        };
        state.tt.put(key, ply, entry);
    }
    best
}

/// Tries to answer whether the score of a position reaches `beta` without
/// going through its moves. None if it can't. See razoring, reverse
/// futility pruning and null-move pruning at the top of the file.
///
/// Only for positions where a yes or no is enough, and where the side to
/// move has more than pawns: in pawn endings having to move can cost
/// everything.
///
/// What it finds out about the position on the way is left in `clues`.
#[allow(clippy::too_many_arguments)]
fn settle_early(
    board: &Board,
    danger: &KingDanger,
    depth: i32,
    beta: i32,
    ply: i32,
    estimate: Estimate,
    clues: &mut Clues,
    state: &mut SearchState,
) -> Option<i32> {
    let Estimate {
        network,
        at_first,
        likely,
        improving,
        likely_cut,
    } = estimate;

    let mut hanging = || {
        let threats = clues
            .threats
            .get_or_insert_with(|| board.threats_by(board.side_to_move.flip()));
        !board.hanging(threats).is_empty()
    };

    // Razoring.
    if depth <= RAZORING_MAX_DEPTH && likely + RAZORING_BASE + RAZORING_MARGIN * depth < beta {
        let score = quiescence(board, danger, beta - 1, beta, ply, Some(network), state);
        if state.stopped || score < beta {
            return Some(score);
        }
    }

    // Reverse futility.
    let safe = likely - REVERSE_FUTILITY_MARGIN * (depth - improving as i32);
    if depth <= REVERSE_FUTILITY_MAX_DEPTH
        && safe >= beta
        && !is_certain(likely)
        && (safe >= beta + REVERSE_FUTILITY_HANGING || !hanging())
    {
        // The evaluation is only a guess, so don't promise all of it.
        return Some((likely + beta) / 2);
    }

    // Null move. Two passes in a row would only lead back to the same
    // position, searched less deeply. When the fifty-move rule is close a
    // pass would hide it, since it resets the clock.
    if depth >= NULL_MOVE_MIN_DEPTH
        && at_first >= beta
        && likely >= beta
        && state.played[ply as usize - 1].is_some()
        && board.halfmove_clock < TT_MAX_CLOCK
        && (likely >= beta + NULL_MOVE_HANGING || !hanging())
    {
        let mut next = board.clone();
        next.pass();
        state.accumulators.pass(ply);
        state.played[ply as usize] = None;
        state.reduced[ply as usize] = 0;
        state.quiet[ply as usize] = None;
        let lead = ((likely - beta) as f32 / NULL_MOVE_EVAL_DIVISOR).min(NULL_MOVE_EVAL_MAX);
        let reduced = depth - (NULL_MOVE_BASE + depth as f32 * NULL_MOVE_PER_PLY + lead) as i32;
        let score = -alpha_beta(
            &next,
            reduced,
            -beta,
            -beta + 1,
            ply + 1,
            !likely_cut,
            state,
        );
        if state.stopped {
            return Some(0);
        }
        if score >= beta {
            // A mate after a pass isn't proven, because nobody has to
            // allow it when the other side really moves.
            return Some(if is_certain(score) { beta } else { score });
        }
        // Why not? If the answer was a capture, the piece there had better
        // move.
        clues.target = state
            .tt
            .get(next.hash(), ply + 1)
            .and_then(|entry| entry.best_move)
            .filter(|mv| mv.is_capture())
            .map(|mv| mv.to());
    }

    None
}

/// What there is to know about a position before searching its moves.
#[derive(Clone, Copy)]
struct Estimate {
    /// What the network says.
    network: i32,
    /// The same with the network's usual errors taken out, see
    /// `correction`.
    at_first: i32,
    /// The same, or the table's score if that is closer to the truth.
    likely: i32,
    /// See the top of the file.
    improving: bool,
    /// See `alpha_beta`.
    likely_cut: bool,
}

/// What is found out while trying to answer without going through the moves,
/// and is useful for ordering them.
#[derive(Default)]
struct Clues {
    /// What the opponent attacks.
    threats: Option<Threats>,
    /// Where the opponent would capture something after a pass.
    target: Option<Square>,
}

/// What a score says that a search with this window came up with.
fn bound(score: i32, alpha: i32, beta: i32) -> Bound {
    if score >= beta {
        Bound::Lower
    } else if score > alpha {
        Bound::Exact
    } else {
        Bound::Upper
    }
}

/// How much less deeply a late move is searched, in parts of a `PLY`. The
/// later the move and the more depth there is to save, the bigger the cut.
/// Both by their logarithm: the tenth move is a lot less likely to be the
/// best than the second, but the thirtieth hardly less than the twentieth.
fn late_move_reduction(depth: i32, count: usize, quiet: bool) -> i32 {
    let log = LOGARITHMS[(depth as usize).min(255)] * LOGARITHMS[count.min(255)];
    let reduction = if quiet {
        LMR_QUIET_BASE + log / LMR_QUIET_DIVISOR
    } else {
        log / LMR_CAPTURE_DIVISOR
    };
    (reduction * PLY as f32) as i32
}

/// The natural logarithms of 1 to 255, worked out once.
static LOGARITHMS: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|n| (n.max(1) as f32).ln()));

/// Searches captures only, until the position is quiet. Same window
/// rules as `alpha_beta`.
///
/// "Stand pat": the side to move is never forced to capture, so it can
/// always settle for the static evaluation. That makes the evaluation a
/// lower bound on the score, and if it already reaches beta we can stop.
/// The exception is a side in check: it has to answer, so all its moves
/// are looked at, until one is found that doesn't get it mated.
///
/// There is no depth limit: every capture removes a piece, so capture
/// sequences always run out.
///
/// Three kinds of capture are skipped. The ones that lose material, so a
/// sacrifice that works is only seen by the main search, a little later.
/// The ones that win too little to reach alpha, even with something extra on
/// top. And the third best and later ones, unless they take back.
///
/// `network` is what the network says about `board`, if the caller knows.
fn quiescence(
    board: &Board,
    danger: &KingDanger,
    mut alpha: i32,
    beta: i32,
    ply: i32,
    mut network: Option<i32>,
    state: &mut SearchState,
) -> i32 {
    if state.visit() || state.repeats(board, ply) {
        return 0;
    }
    if ply >= LAST_PLY {
        return state.evaluate(board, ply);
    }

    let in_check = danger.in_check;
    // The table is used like in `alpha_beta`.
    let exact = state.limits.exact;
    let key = state.keys[state.root + ply as usize];
    let known = state.tt.get(key, ply);
    if let Some(entry) = known
        && ply > 1
        && !exact
        && beta - alpha == 1
        && board.halfmove_clock < TT_MAX_CLOCK
        && let Some(score) = entry.cutoff(0, alpha, beta)
    {
        return score;
    }

    let mut moves = if in_check {
        board.legal_moves_in(danger)
    } else {
        MoveList::new()
    };
    if in_check && moves.is_empty() {
        return -MATE + ply;
    }
    if fifty_moves(board) {
        return 0;
    }

    let old_alpha = alpha;
    let before = state.before(ply);
    let mut best = -INFINITY;
    let mut best_move = None;
    // What a capture gets us to at most, before counting what it wins.
    let mut hope = -INFINITY;
    if !in_check {
        network = network.or(known.and_then(|entry| entry.eval));
        let network = *network.get_or_insert_with(|| state.evaluate(board, ply));
        let eval = network + state.correct(board, before[0]);
        hope = eval + CAPTURE_MARGIN;
        best = match known {
            Some(entry) if !exact && !is_certain(entry.score) => entry.refine(eval),
            _ => eval,
        };
        // Only looked at where it can make a difference, because it takes time.
        if !exact && best >= beta && best < beta + TWO_HANGING {
            let threats = board.threats_by(board.side_to_move.flip());
            if board.hanging(&threats).count() >= 2 {
                best -= TWO_HANGING;
            }
        }
        if best >= beta {
            // The evaluation is only a guess, so don't promise all of it.
            if !exact && !is_certain(best) && !is_certain(beta) {
                best = (3 * best + beta) / 4;
            }
            let entry = Entry {
                best_move: None,
                score: best,
                depth: 0,
                bound: Bound::Lower,
                eval: Some(network),
            };
            state.tt.put(key, ply, entry);
            return best;
        }
        alpha = alpha.max(best);
        moves = board.legal_captures(danger);
    }

    let first = known.and_then(|entry| entry.best_move);
    let attacked = if in_check {
        board.attacked_by(board.side_to_move.flip())
    } else {
        Bitboard::EMPTY
    };
    let here = state.history.here(board, before, attacked);
    let mut scores = List::new();
    for &mv in &moves {
        let score = if first == Some(mv) {
            TABLE_MOVE
        } else if is_quiet(mv) {
            here.score(board, mv)
        } else {
            state.tt.prefetch(board.likely_hash_after(mv));
            TACTICAL_BASE + mvv_lva(board, mv) + state.history.capture_score(board, mv) / 4
        };
        scores.push(score);
    }

    for i in 0..moves.len() {
        let mv = pick_best(&mut moves, &mut scores, i);
        // In check, skip nothing before there is a way out.
        if !in_check || (best > -CERTAIN && !exact) {
            // The quiet moves come last, so these are all that's left.
            if is_quiet(mv) {
                break;
            }
            let most = hope + victim_value(board, mv);
            if !in_check && !exact && most <= alpha && mv.promoted_to().is_none() {
                best = best.max(most);
                continue;
            }
            // After the most promising ones, only take back.
            let takes_back = before[0].is_some_and(|last| last.to() == mv.to());
            if !in_check
                && !exact
                && i >= QUIESCENCE_MOVES
                && !takes_back
                && mv.promoted_to().is_none()
            {
                continue;
            }
            // Whoever would lose material by capturing just doesn't.
            if loses_material(board, mv) {
                continue;
            }
            // A side that is behind needs to win something.
            let limit = hope - CAPTURE_MARGIN + EVEN_TRADE_MARGIN;
            if !in_check
                && !exact
                && limit <= alpha
                && mv.promoted_to().is_none()
                && !gains(board, mv, 1)
            {
                best = best.max(limit);
                continue;
            }
        }
        let mut next = board.clone();
        next.make_move(mv);
        state.accumulators.make_move(ply, board, mv);
        state.played[ply as usize] = Some(Played::new(board, mv));
        let score = -quiescence(
            &next,
            &next.king_danger(),
            -beta,
            -alpha,
            ply + 1,
            None,
            state,
        );
        if state.stopped {
            return 0;
        }
        if score > best {
            best = score;
            if score > alpha {
                alpha = score;
                best_move = Some(mv);
                if score >= beta {
                    break;
                }
            }
        }
    }
    let entry = Entry {
        best_move,
        score: best,
        depth: 0,
        bound: bound(best, old_alpha, beta),
        eval: network,
    };
    state.tt.put(key, ply, entry);
    best
}

/// Finds the highest scored move from position `i` on, swaps it into
/// position `i` and returns it.
///
/// This is a selection sort done one step at a time. Sorting the whole
/// list up front would be wasted work whenever the first move or two
/// already cause a cutoff, which is exactly what good ordering aims for.
fn pick_best(moves: &mut [Move], scores: &mut [i32], i: usize) -> Move {
    // Each score is put together with its position in one number, so the
    // compiler can look for the highest one without any jumps. The first of
    // equal scores wins.
    let mut top = i32::MIN;
    for (j, &score) in scores[..moves.len()].iter().enumerate().skip(i) {
        top = top.max(score * MAX_MOVES as i32 + (MAX_MOVES - 1 - j) as i32);
    }
    let best = MAX_MOVES - 1 - top.rem_euclid(MAX_MOVES as i32) as usize;
    moves.swap(i, best);
    scores.swap(i, best);
    moves[i]
}

/// Takes out the moves from position `from` on that `keep` is false for,
/// and returns how many there were.
fn drop_moves(
    moves: &mut MoveList,
    scores: &mut [i32],
    from: usize,
    keep: impl Fn(Move) -> bool,
) -> i32 {
    let mut kept = from;
    for i in from..moves.len() {
        if keep(moves[i]) {
            moves[kept] = moves[i];
            scores[kept] = scores[i];
            kept += 1;
        }
    }
    let dropped = moves.len() - kept;
    moves.truncate(kept);
    dropped as i32
}

/// A move that neither captures nor promotes. Only these are remembered as
/// killers. Captures have a history of their own, because they are mostly
/// ordered by what they win.
fn is_quiet(mv: Move) -> bool {
    !mv.is_capture() && mv.promoted_to().is_none()
}

// Ordering scores, highest tried first. They hardly overlap: first
// the table's move, then captures and queen promotions, then the killers,
// then the other quiet moves, then captures that lose material, and
// underpromotions last.
const TABLE_MOVE: i32 = 2_000_000;
const TACTICAL_BASE: i32 = 1_000_000;
const KILLER_1: i32 = 900_000;
const KILLER_2: i32 = 800_000;
/// How much the captured piece counts against the history of captures, and
/// how much history makes up for a centipawn lost in the exchange.
const CAPTURE_VALUE: i32 = 17;
const CAPTURE_HISTORY: i32 = 116;
/// How much it counts, on the scale of the history, that a piece gets away
/// from something cheaper. By kind of piece; the king is never in danger
/// this way, and nothing is cheaper than a pawn.
const THREAT: [i32; 6] = [0, 3_100, 3_100, 6_400, 9_500, 0];
/// The same for a move that attacks something worth more.
const ATTACK: i32 = 2_849;
/// The same for a piece that the opponent would take after a pass.
const LOST_BY_PASSING: i32 = 4_742;
/// Below any history score, which is the sum of three numbers of at most
/// 16,384 either way, and of the points for threats.
const LOSING_CAPTURE: i32 = -80_000;
const UNDERPROMOTION: i32 = -120_000;

/// Two quiet moves per ply that recently caused a cutoff there. Positions
/// at the same ply in sister lines often have the same refutation, e.g. a
/// move that attacks a loose piece.
type Killers = [[Option<Move>; 2]; MAX_PLY];

/// `mv` caused a cutoff at the ply these killers belong to.
fn remember_killer(killers: &mut [Option<Move>; 2], mv: Move) {
    if killers[0] != Some(mv) {
        killers[1] = killers[0];
        killers[0] = Some(mv);
    }
}

/// The guess at how good `mv` is, used to pick the order. `before` is how
/// the position was reached.
fn order_score(
    board: &Board,
    mv: Move,
    killers: [Option<Move>; 2],
    history: &History,
    here: &Here,
    threats: &Threats,
) -> i32 {
    match mv.promoted_to() {
        // Promoting to a rook or bishop is almost never better than
        // a queen, and a knight only in rare tactics, so try them last.
        Some(kind) if kind != PieceKind::Queen => return UNDERPROMOTION + mvv_lva(board, mv),
        Some(_) => return TACTICAL_BASE + mvv_lva(board, mv),
        None => {}
    }
    if mv.is_capture() {
        // What has worked before may lose a little more, and what hasn't
        // has to win something.
        let history = history.capture_score(board, mv);
        let gain = victim_value(board, mv) * CAPTURE_VALUE;
        return if gains(board, mv, -history / CAPTURE_HISTORY) {
            TACTICAL_BASE + gain + history
        } else {
            LOSING_CAPTURE + gain + history / 4
        };
    }
    if killers[0] == Some(mv) {
        KILLER_1
    } else if killers[1] == Some(mv) {
        KILLER_2
    } else {
        here.score(board, mv) + safety(board, mv, threats)
    }
}

/// Points for a quiet move that saves a piece from something cheaper, or
/// minus points if it puts the piece where something cheaper can take it.
fn safety(board: &Board, mv: Move, threats: &Threats) -> i32 {
    let kind = board.piece_on(mv.from()).unwrap().kind.index();
    let danger = threats.by_cheaper[kind];
    let saved = danger.contains(mv.from()) as i32 - danger.contains(mv.to()) as i32;
    saved * THREAT[kind]
}

/// Points for a quiet move that attacks something worth more than the piece
/// itself. `attacking` holds the squares where that is so.
fn attack(board: &Board, mv: Move, attacking: &ByKind) -> i32 {
    let kind = board.piece_on(mv.from()).unwrap().kind.index();
    attacking[kind].contains(mv.to()) as i32 * ATTACK
}

/// MVV-LVA: most valuable victim, least valuable attacker. The victim
/// decides first (taking a queen before taking a pawn); between captures
/// of the same victim, the cheaper attacker goes first, since PxN loses
/// nothing even if the knight was defended, while QxN might lose the
/// queen. Promotions count what the pawn turns into as part of the gain.
fn mvv_lva(board: &Board, mv: Move) -> i32 {
    let attacker = board
        .piece_on(mv.from())
        .map_or(0, |p| PIECE_VALUES[p.kind.index()]);
    // The king's value is 0 in the evaluation, but as an attacker it
    // should sort last: it can only take undefended pieces anyway.
    let attacker = if attacker == 0 { 1_000 } else { attacker };
    victim_value(board, mv) * 16 - attacker / 10
}

/// What a capture or promotion wins, ignoring what happens next: the
/// captured piece, plus the gain from promoting a pawn. Only used to
/// decide which move to try first.
fn victim_value(board: &Board, mv: Move) -> i32 {
    let captured = if mv.is_en_passant() {
        PIECE_VALUES[PieceKind::Pawn.index()]
    } else {
        board
            .piece_on(mv.to())
            .map_or(0, |p| PIECE_VALUES[p.kind.index()])
    };
    let promotion = mv.promoted_to().map_or(0, |kind| {
        PIECE_VALUES[kind.index()] - PIECE_VALUES[PieceKind::Pawn.index()]
    });
    captured + promotion
}

/// Whether `score` stands for a mate or a result from the endgame tables, by
/// either side.
fn is_certain(score: i32) -> bool {
    score.abs() >= CERTAIN
}

/// Number of moves until mate if `score` is a mate score: positive when
/// the side to move gives mate, negative when it gets mated.
pub fn mate_in(score: i32) -> Option<i32> {
    if score.abs() < MATE_THRESHOLD {
        return None;
    }
    let plies = MATE - score.abs();
    let moves = (plies + 1) / 2;
    Some(if score > 0 { moves } else { -moves })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The score the search uses at the root.
    fn evaluate(board: &Board) -> i32 {
        let mut memory = Memory::new(1);
        SearchState::new(
            board,
            &[],
            Limits::depth(1),
            &memory.table,
            &mut memory.threads[0],
            &UNDISTURBED,
        )
        .evaluate(board, 0)
    }

    fn best(fen: &str, depth: u32) -> (String, i32) {
        let r = search(&Board::from_fen(fen).unwrap(), depth);
        (r.best_move.unwrap().to_string(), r.score)
    }

    #[test]
    fn mate_in_one() {
        // Back-rank mate: Ra8.
        let fen = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1";
        assert_eq!(best(fen, 1), ("a1a8".to_string(), MATE - 1));
        // Deeper searches still take the quickest mate.
        assert_eq!(best(fen, 3), ("a1a8".to_string(), MATE - 1));
    }

    #[test]
    fn mate_in_two() {
        // King and rook against king. Rh8+ is not mate (Ka7), but Kb6 or
        // Kc7 first leaves the black king one square and then mates.
        let fen = "k7/8/2K5/8/8/8/8/7R w - - 0 1";
        let (mv, score) = best(fen, 3);
        assert_eq!(score, MATE - 3);
        assert_eq!(mate_in(score), Some(2));
        assert!(mv == "c6b6" || mv == "c6c7", "{mv}");
        // Two plies is not enough to see it.
        let (_, shallow) = best(fen, 2);
        assert!(mate_in(shallow).is_none());
    }

    #[test]
    fn no_moves_is_mate_or_stalemate() {
        // Black is checkmated.
        let mated = search(
            &Board::from_fen("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1").unwrap(),
            3,
        );
        assert_eq!(mated.best_move, None);
        assert_eq!(mated.score, -MATE);
        assert_eq!(mate_in(mated.score), Some(0));
        // Black is stalemated.
        let stalemate = search(
            &Board::from_fen("k7/2Q5/1K6/8/8/8/8/8 b - - 0 1").unwrap(),
            3,
        );
        assert_eq!(stalemate.best_move, None);
        assert_eq!(stalemate.score, 0);
    }

    #[test]
    fn avoids_getting_mated() {
        // Black to move, white threatens Ra8 mate. Black has to make
        // luft or cover the back rank; the score must not be a mate.
        let fen = "6k1/5ppp/8/8/8/8/8/R5K1 b - - 0 1";
        let (_, score) = best(fen, 3);
        assert!(mate_in(score).is_none(), "{score}");
    }

    #[test]
    fn takes_hanging_queen() {
        let fen = "4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1";
        for depth in 1..=3 {
            let (mv, score) = best(fen, depth);
            assert_eq!(mv, "d2d5", "depth {depth}");
            assert!(score > 300, "depth {depth}: {score}");
        }
    }

    #[test]
    fn takes_hanging_knight() {
        let fen = "4k3/8/8/3n4/8/8/3R4/4K3 w - - 0 1";
        let (mv, score) = best(fen, 1);
        assert_eq!(mv, "d2d5");
        assert!(score > 200, "{score}");
    }

    #[test]
    fn leaves_pawn_defended_by_pawn() {
        // Qxd6 wins a pawn, but cxd6 then wins the queen. Without
        // quiescence a depth 1 search stops right after Qxd6 and takes.
        let fen = "4k3/2p5/3p4/8/8/8/3Q4/4K3 w - - 0 1";
        for depth in 1..=3 {
            let (mv, _) = best(fen, depth);
            assert_ne!(mv, "d2d6", "depth {depth}");
        }
    }

    #[test]
    fn no_fake_advantage_after_e4_e5() {
        // Before quiescence, depth 3 rated White at +130: the search ended
        // on a capture and never saw the recapture.
        let b = Board::from_fen("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
            .unwrap();
        // A real search needs a few plies to see the quiet replies.
        for depth in 4..=6 {
            let r = search(&b, depth);
            assert!(r.score.abs() <= 70, "depth {depth}: {}", r.score);
        }
    }

    #[test]
    fn quiescence_finds_recapture() {
        // White to move, already a pawn up on material, nothing to take:
        // quiescence is just the evaluation.
        let quiet = Board::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        let mut memory = Memory::new(1);
        let mut state = SearchState::new(
            &quiet,
            &[],
            Limits::depth(1),
            &memory.table,
            &mut memory.threads[0],
            &UNDISTURBED,
        );
        assert_eq!(
            quiescence(
                &quiet,
                &quiet.king_danger(),
                -INFINITY,
                INFINITY,
                0,
                None,
                &mut state
            ),
            evaluate(&quiet)
        );
        assert_eq!(state.nodes, 1);
        // Black just played ...Rxd4 and White can take back with the
        // pawn on c3, so the position is worth a rook to White, not
        // what the static evaluation says.
        let b = Board::from_fen("4k3/8/8/8/3r4/2P5/8/4K3 w - - 0 1").unwrap();
        let mut state = SearchState::new(
            &b,
            &[],
            Limits::depth(1),
            &memory.table,
            &mut memory.threads[0],
            &UNDISTURBED,
        );
        let q = quiescence(
            &b,
            &b.king_danger(),
            -INFINITY,
            INFINITY,
            0,
            None,
            &mut state,
        );
        assert!(q > evaluate(&b) + 400, "{q} vs {}", evaluate(&b));
    }

    #[test]
    fn alpha_beta_matches_negamax() {
        // With everything off that can miss a move the two have to agree.
        // Plain negamax runs the capture search with no pruning at all,
        // which gets very slow in positions full of captures, so the
        // busy middlegames are only checked to depth 2.
        let fens = [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                3,
            ),
            (
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                2,
            ),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3),
            (
                "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
                2,
            ),
        ];
        for (fen, max_depth) in fens {
            let b = Board::from_fen(fen).unwrap();
            for depth in 1..=max_depth {
                let limits = Limits {
                    exact: true,
                    ..Limits::depth(depth)
                };
                let mut memory = Memory::new(1);
                let ab = deepen(&b, &[], limits, &mut memory, &UNDISTURBED, |_| {});
                let nm = search_negamax(&b, depth);
                assert_eq!(ab.score, nm.score, "{fen} depth {depth}");
                // Several moves can be equally good, and which of them is
                // tried first differs. But it has to be one of those.
                let mv = ab.best_move.unwrap();
                let mut next = b.clone();
                next.make_move(mv);
                let mut state = SearchState::new(
                    &b,
                    &[],
                    limits,
                    &memory.table,
                    &mut memory.threads[0],
                    &UNDISTURBED,
                );
                state.accumulators.make_move(0, &b, mv);
                let score = -negamax(&next, depth - 1, 1, &mut state);
                assert_eq!(score, nm.score, "{fen} depth {depth} {mv}");
                // At depth 1 there is nothing to prune yet, and moves that
                // turn out better than expected are searched twice.
                assert!(depth == 1 || ab.nodes <= nm.nodes);
            }
        }
    }

    #[test]
    fn no_passing_in_pawn_endings() {
        // Black has to give way to the white king and would love to pass.
        // A search that thinks it can gets the score wrong. Late move
        // reductions need one ply more than negamax to see it, and depth
        // 6 is enough for both.
        let fens = [
            "8/8/4p3/4P3/5K2/8/8/2k5 b - - 0 1",
            "8/2p5/2P5/5K2/8/6k1/8/8 b - - 0 1",
        ];
        for fen in fens {
            let b = Board::from_fen(fen).unwrap();
            assert_eq!(search(&b, 6).score, search_negamax(&b, 6).score, "{fen}");
        }
    }

    #[test]
    fn pruning_cuts_nodes() {
        // Depth 6 takes about 5 thousand nodes. It was 33 thousand in 1.0.0.
        let b = Board::from_fen("r2q1rk1/pp2bppp/2n1bn2/3p4/3N4/2N1B3/PPP1BPPP/R2Q1RK1 w - - 0 1")
            .unwrap();
        let r = search(&b, 6);
        assert!(r.nodes < 5_500, "{}", r.nodes);
    }

    /// Plays `moves` from `fen`; returns the final position and the keys
    /// of the ones before it.
    fn play(fen: &str, moves: &str) -> (Board, Vec<u64>) {
        let mut board = Board::from_fen(fen).unwrap();
        let mut keys = Vec::new();
        for text in moves.split_whitespace() {
            keys.push(board.hash());
            board.make_move(board.parse_move(text).unwrap());
        }
        (board, keys)
    }

    fn is_repetition(fen: &str, moves: &str, root_ply: usize) -> bool {
        let (board, keys) = play(fen, moves);
        let mut memory = Memory::new(1);
        let mut state = SearchState::new(
            &board,
            &[],
            Limits::depth(1),
            &memory.table,
            &mut memory.threads[0],
            &UNDISTURBED,
        );
        state.root = root_ply;
        let ply = (keys.len() - root_ply) as i32;
        state.keys = keys;
        state.repeats(&board, ply)
    }

    #[test]
    fn repetition_counts() {
        let start = crate::fen::STARTPOS;
        let shuffle = "g1f3 g8f6 f3g1 f6g8";
        // The starting position for the second time, all of it played.
        assert!(!is_repetition(start, shuffle, 3));
        // For the third time.
        assert!(is_repetition(start, &format!("{shuffle} {shuffle}"), 7));
        // Twice, both within the search.
        assert!(is_repetition(start, "e2e4 g8f6 g1f3 f6g8 f3g1", 0));
        // A pawn move in between: not the same position.
        assert!(!is_repetition(start, "g1f3 g8f6 f3g1 e7e6 g1f3 f6g8", 0));
    }

    #[test]
    fn winning_side_avoids_the_third_repetition() {
        // White is a rook up. Kg1-h1 back and forth has already brought
        // the position with the king on h1 up twice.
        let fen = "6k1/5ppp/8/8/8/8/R4PPP/6K1 w - - 0 1";
        let (board, keys) = play(fen, "g1h1 g8h8 h1g1 h8g8 g1h1 g8h8 h1g1 h8g8");
        // One table for all, the way it is in a game.
        let mut memory = Memory::new(1);
        for depth in 1..=4 {
            let r = deepen(
                &board,
                &keys,
                Limits::depth(depth),
                &mut memory,
                &UNDISTURBED,
                |_| {},
            );
            assert_ne!(r.best_move.unwrap().to_string(), "g1h1", "depth {depth}");
            assert!(r.score > 300, "depth {depth}: {}", r.score);
        }
    }

    #[test]
    fn losing_side_takes_the_repetition() {
        // Black is a rook down, but Kh8 brings the position up for the
        // third time.
        let fen = "6k1/5ppp/8/8/8/8/R4PPP/6K1 w - - 0 1";
        let (board, keys) = play(fen, "g1h1 g8h8 h1g1 h8g8 g1h1 g8h8 h1g1 h8g8 g1h1");
        let mut memory = Memory::new(1);
        let r = deepen(
            &board,
            &keys,
            Limits::depth(1),
            &mut memory,
            &UNDISTURBED,
            |_| {},
        );
        assert_eq!(
            (r.best_move.unwrap().to_string().as_str(), r.score),
            ("g8h8", 0)
        );
    }

    #[test]
    fn fifty_move_rule() {
        // Every quiet move ends the game in a draw, except mate.
        let (_, score) = best("7k/8/8/8/8/8/R7/K7 w - - 99 100", 3);
        assert_eq!(score, 0);
        let (mv, score) = best("6k1/5ppp/8/8/8/8/8/R5K1 w - - 99 100", 3);
        assert_eq!((mv.as_str(), score), ("a1a8", MATE - 1));
        // Moving the pawn starts the count again.
        let (mv, score) = best("7k/8/8/8/8/8/R6P/K7 w - - 99 100", 3);
        assert!(mv.starts_with("h2") && score > 300, "{mv} {score}");
    }

    #[test]
    fn table_saves_work() {
        // Searching the same position again starts from the best moves of
        // the first time, and skips whatever was settled then. How much
        // that saves varies a lot, so add up a few positions.
        let fens = [
            "r2q1rk1/pp2bppp/2n1bn2/3p4/3N4/2N1B3/PPP1BPPP/R2Q1RK1 w - - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "2r2rk1/1bqnbppp/pp1ppn2/8/2PNP3/1PN1BP2/P2QB1PP/2RR2K1 w - - 0 15",
            "4r1k1/pp3ppp/2p5/3n4/3P4/P4N2/1P3PPP/3R2K1 w - - 0 25",
        ];
        let nodes = |keep: bool| -> u64 {
            let again = |fen: &&str| {
                let b = Board::from_fen(fen).unwrap();
                let limits = Limits::depth(7);
                let mut memory = Memory::new(1);
                deepen(&b, &[], limits, &mut memory, &UNDISTURBED, |_| {});
                if !keep {
                    memory.table.clear();
                }
                deepen(&b, &[], limits, &mut memory, &UNDISTURBED, |_| {}).nodes
            };
            fens.iter().map(again).sum()
        };
        let (with, without) = (nodes(true), nodes(false));
        assert!(with < without, "{with} and {without}");
    }

    #[test]
    fn mates_in_time_with_a_kept_table() {
        // King and rook against king, both sides played with one table.
        let mut board = Board::from_fen("8/8/8/3k4/8/8/8/R3K3 w - - 0 1").unwrap();
        let mut memory = Memory::new(1);
        let mut keys = Vec::new();
        for _ in 0..100 {
            let r = deepen(
                &board,
                &keys,
                Limits::depth(8),
                &mut memory,
                &UNDISTURBED,
                |_| {},
            );
            let Some(mv) = r.best_move else { break };
            keys.push(board.hash());
            board.make_move(mv);
        }
        assert!(
            board.legal_moves().is_empty() && board.in_check(),
            "{}",
            board.to_fen()
        );
    }

    #[test]
    fn several_threads() {
        let b =
            Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
                .unwrap();
        let mut memory = Memory::new(1);
        for threads in [3, 2, 1, 4] {
            memory.set_threads(threads);
            // More threads than cores must work too, and none may be left
            // behind when the first one is done.
            for _ in 0..5 {
                let mut depths = 0;
                let limits = Limits::depth(7);
                let r = deepen(&b, &[], limits, &mut memory, &UNDISTURBED, |_| depths += 1);
                assert_eq!((r.depth, depths), (7, 7));
                assert!(b.legal_moves().contains(&r.best_move.unwrap()));
            }
        }
        // A mate is still a mate.
        let b = Board::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap();
        let r = deepen(&b, &[], Limits::depth(5), &mut memory, &UNDISTURBED, |_| {});
        assert_eq!(
            (r.score, r.best_move.unwrap().to_string()),
            (MATE - 1, "a1a8".to_string())
        );
    }

    #[test]
    fn stops_when_told_to() {
        let control = Control::default();
        control.stop.store(true, atomic::Ordering::Relaxed);
        let b = Board::startpos();
        let mut memory = Memory::new(1);
        let r = deepen(
            &b,
            &[],
            Limits::depth(MAX_DEPTH),
            &mut memory,
            &control,
            |_| {},
        );
        assert!(b.legal_moves().contains(&r.best_move.unwrap()));
        assert!(r.nodes <= CLOCK_INTERVAL);

        let limits = Limits {
            nodes: Some(1_000),
            ..Limits::depth(MAX_DEPTH)
        };
        let r = deepen(&b, &[], limits, &mut memory, &UNDISTURBED, |_| {});
        assert!(r.nodes <= 1_000, "{}", r.nodes);
    }

    #[test]
    fn pick_best_goes_in_score_order() {
        let b = Board::startpos();
        let mut moves = b.legal_moves();
        let mut scores = [0; MAX_MOVES];
        for (i, score) in scores[..moves.len()].iter_mut().enumerate() {
            *score = (i as i32 * 7) % 11;
        }
        let mut last = i32::MAX;
        for i in 0..moves.len() {
            pick_best(&mut moves, &mut scores, i);
            assert!(scores[i] <= last);
            last = scores[i];
        }
    }

    #[test]
    fn finds_hanging_pieces() {
        // The pawn attacks the knight. The rook attacks the bishop, but that
        // is worth less than a rook.
        let b = Board::from_fen("4k3/8/8/4p3/3N4/r2B4/8/4K3 w - - 0 1").unwrap();
        let hanging = b.hanging(&b.threats_by(Color::Black));
        assert_eq!(hanging.count(), 1);
        assert!(hanging.contains(b.parse_move("d4b3").unwrap().from()));
    }

    #[test]
    fn attacks_on_bigger_pieces_get_points() {
        let b = Board::from_fen("4k3/8/3q4/8/8/8/2P5/1N2K2R w - - 0 1").unwrap();
        let attacking = b.attacking_squares(&b.threats_by(Color::Black));
        let points = |mv| attack(&b, b.parse_move(mv).unwrap(), &attacking);
        // From h6 the rook attacks the queen, and the knight not yet.
        assert_eq!(points("h1h6"), ATTACK);
        assert_eq!(points("b1c3"), 0);
        // A pawn attacks to both sides, but not round the edge.
        let b = Board::from_fen("4k3/8/7n/8/P5P1/8/8/4K3 w - - 0 1").unwrap();
        let attacking = b.attacking_squares(&b.threats_by(Color::Black));
        let points = |mv| attack(&b, b.parse_move(mv).unwrap(), &attacking);
        assert_eq!(points("g4g5"), ATTACK);
        assert_eq!(points("a4a5"), 0);
    }

    #[test]
    fn threatened_pieces_move_first() {
        // The pawn on e5 attacks the knight on d4 and the square f4.
        let b = Board::from_fen("4k3/8/8/4p3/3N3P/8/8/R3K3 w - - 0 1").unwrap();
        let threats = b.threats_by(Color::Black);
        let points = |mv| safety(&b, b.parse_move(mv).unwrap(), &threats);
        assert!(points("d4b3") > 0);
        assert_eq!(points("a1a3"), 0);
        let b = Board::from_fen("4k3/8/8/4p3/7P/8/8/R3K1N1 w - - 0 1").unwrap();
        let threats = b.threats_by(Color::Black);
        assert_eq!(safety(&b, b.parse_move("g1f3").unwrap(), &threats), 0);
        let b = Board::from_fen("4k3/8/8/4p3/R6P/8/8/4K3 w - - 0 1").unwrap();
        let threats = b.threats_by(Color::Black);
        assert!(safety(&b, b.parse_move("a4f4").unwrap(), &threats) < 0);
        // The king doesn't mind what kind of piece attacks a square.
        assert_eq!(safety(&b, b.parse_move("e1e2").unwrap(), &threats), 0);
    }

    #[test]
    fn captures_ordered_by_mvv_lva() {
        // White can take the queen on d5 with the pawn or the rook, or
        // take the knight on b5 with the pawn. PxQ first, then RxQ,
        // then PxN, and the quiet moves after all of them.
        let b = Board::from_fen("4k3/8/8/1n1q4/2P5/8/3R4/4K3 w - - 0 1").unwrap();
        let history = History::new();
        let mut moves = b.legal_moves();
        let here = history.here(&b, [None; 2], Bitboard::EMPTY);
        let threats = b.threats_by(Color::Black);
        let mut scores = [0; MAX_MOVES];
        for (i, &mv) in moves.iter().enumerate() {
            scores[i] = order_score(&b, mv, [None; 2], &history, &here, &threats);
        }
        let order: Vec<String> = (0..moves.len())
            .map(|i| pick_best(&mut moves, &mut scores, i).to_string())
            .collect();
        assert_eq!(&order[..3], ["c4d5", "d2d5", "c4b5"]);
    }

    #[test]
    fn losing_captures_come_after_quiet_moves() {
        // The pawn on d5 is protected, the one on a2 isn't.
        let b = Board::from_fen("4k3/8/4p3/3p4/8/8/p2Q4/4K3 w - - 0 1").unwrap();
        let history = History::new();
        let here = history.here(&b, [None; 2], Bitboard::EMPTY);
        let threats = b.threats_by(Color::Black);
        let score = |mv| {
            order_score(
                &b,
                b.parse_move(mv).unwrap(),
                [None; 2],
                &history,
                &here,
                &threats,
            )
        };
        assert!(score("d2a2") > score("d2d3"));
        assert!(score("d2d5") < score("d2d3"));
    }

    #[test]
    fn finds_a_queen_sacrifice() {
        // Smothered mate: the queen gives herself up on g8, the rook has
        // to take her, and the knight mates on f7. It takes a few plies
        // more than the mate is long, because losing a queen looks bad.
        let (mv, score) = best("r6k/6pp/7N/8/2Q5/8/8/6K1 w - - 0 1", 6);
        assert_eq!((mv.as_str(), mate_in(score)), ("c4g8", Some(2)));
    }

    #[test]
    fn ordering_cuts_nodes() {
        // Kiwipete depth 3 took about 1.3 million nodes before move
        // ordering and about 18 thousand after. Catches the ordering
        // being broken by accident.
        let b =
            Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
                .unwrap();
        let r = search(&b, 3);
        assert!(r.nodes < 100_000, "{}", r.nodes);
    }

    #[test]
    fn mate_in_reports_moves() {
        assert_eq!(mate_in(MATE - 1), Some(1));
        assert_eq!(mate_in(MATE - 3), Some(2));
        assert_eq!(mate_in(-(MATE - 2)), Some(-1));
        assert_eq!(mate_in(150), None);
    }
}
