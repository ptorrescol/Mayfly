//! Deciding how long to think about a move.
//!
//! There are two limits. The soft one is what we would like to spend:
//! once it has passed, no new depth is started. The hard one is checked
//! during the search and stops it on the spot, because the next depth
//! can turn out much slower than expected.
//!
//! Not every move deserves the same time. While the search runs, the soft
//! limit is stretched when the choice looks difficult and shortened when
//! it looks easy (see `Outlook`). The hard one always stays the same.

use std::time::{Duration, Instant};

/// Time kept back for the delay between the engine printing its move and
/// the GUI stopping the clock. Losing a few milliseconds of thinking
/// costs nothing compared with losing the game on time. The user can ask
/// for more, see `parse_go` in `uci.rs`.
pub const OVERHEAD: Duration = Duration::from_millis(10);

/// The last part of the clock, which is never planned for thinking. With
/// an increment it only has to cover the odd hiccup of the computer.
const RESERVE: Duration = Duration::from_millis(30);

/// The same without an increment. Even an instant move costs a little
/// time, so this is what the final moves of a long game are played on.
const RESERVE_NO_INCREMENT: Duration = Duration::from_millis(100);

/// How many more moves we pretend the game will last, unless the GUI says
/// more time is coming sooner. The time left is divided by this again on
/// every move, so it shrinks but never runs out.
const MOVES_TO_GO: u32 = 21;

/// How the soft limit changes, in percent, with the number of depths in a
/// row that have agreed on the best move: fewer than 2, 4, 6, or more.
const STABLE_PERCENT: [u32; 4] = [173, 119, 81, 47];

/// When nearly all positions searched were about the best move, the others
/// were easy to refute.
const EASY_EFFORT: u64 = 86;
const EASY_PERCENT: u32 = 54;

/// The score has just dropped, so we may be in trouble.
const DROP_PERCENT: u32 = 140;

/// Taking back a piece is usually the only sensible move.
const RECAPTURE_PERCENT: u32 = 8;

/// The hard limit, in percent of the soft one.
const HARD_PERCENT: u32 = 290;

/// What a finished depth says about how difficult the choice is.
#[derive(Debug, Clone, Copy, Default)]
pub struct Outlook {
    /// How many depths in a row have had the same best move.
    pub stable_depths: u32,
    /// The share of all positions searched below the best move, in percent.
    pub effort: u64,
    /// The score is clearly worse than at the last depth.
    pub score_dropped: bool,
    /// The move takes back a piece and was the best one at every depth.
    pub recapture: bool,
}

impl Outlook {
    /// What to multiply the soft limit by.
    fn scale(&self) -> f64 {
        let percent = |p: u32| p as f64 / 100.0;
        let mut scale = percent(STABLE_PERCENT[(self.stable_depths / 2).min(3) as usize]);
        if self.effort >= EASY_EFFORT {
            scale *= percent(EASY_PERCENT);
        }
        if self.score_dropped {
            scale *= percent(DROP_PERCENT);
        }
        if self.recapture {
            scale = scale.min(percent(RECAPTURE_PERCENT));
        }
        scale
    }
}

/// How long one move may take, counted from `start`.
#[derive(Debug, Clone, Copy)]
pub struct TimeBudget {
    start: Instant,
    soft: Duration,
    hard: Duration,
    /// Whether time that isn't used is lost.
    fixed: bool,
}

impl TimeBudget {
    /// A fixed time for this move. Nothing is gained by finishing early,
    /// so both limits are the same.
    pub fn move_time(start: Instant, time: Duration) -> TimeBudget {
        let limit = without_overhead(time);
        TimeBudget {
            start,
            soft: limit,
            hard: limit,
            fixed: true,
        }
    }

    /// A share of the time left on our clock plus the increment. A
    /// slow depth may take almost three times that, but never more than half
    /// the clock.
    ///
    /// `moves_to_go` is how many moves are left until the clock gets more
    /// time, in controls like 40 moves in 5 minutes. Time saved carries
    /// over, so even the last move before that keeps to half the clock.
    ///
    /// Once only the reserve is left, thinking is paid for by the
    /// increment alone. Without one the engine moves almost instantly.
    pub fn from_clock(
        start: Instant,
        left: Duration,
        increment: Duration,
        moves_to_go: Option<u32>,
    ) -> TimeBudget {
        let reserve = if increment.is_zero() {
            RESERVE_NO_INCREMENT
        } else {
            RESERVE
        };
        let usable = left.saturating_sub(reserve);
        let moves = moves_to_go.unwrap_or(MOVES_TO_GO).clamp(1, MOVES_TO_GO);
        let target = usable / moves + increment;
        let hard = (target * HARD_PERCENT / 100)
            .min((usable + increment) / 2)
            .min(without_overhead(left) / 2);
        TimeBudget {
            start,
            soft: target.min(hard),
            hard,
            fixed: false,
        }
    }

    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    /// The search has to stop now.
    pub fn out_of_time(&self) -> bool {
        self.elapsed() >= self.hard
    }

    /// Whether to start another depth, given how difficult the choice looks.
    /// It doesn't matter if there is hardly time to finish it. The last best
    /// move is tried first, so anything better that turns up before the time
    /// is over can be trusted.
    pub fn allows_next_depth(&self, outlook: Outlook) -> bool {
        let elapsed = self.elapsed();
        if elapsed >= self.hard {
            return false;
        }
        // With a fixed move time, unused time is lost anyway: try.
        if self.fixed {
            return true;
        }
        elapsed.as_secs_f64() < self.soft.as_secs_f64() * outlook.scale()
    }
}

/// `time` minus the overhead, or half of it when there is hardly any
/// time left.
fn without_overhead(time: Duration) -> Duration {
    time - OVERHEAD.min(time / 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn move_time_keeps_a_margin() {
        let now = Instant::now();
        assert_eq!(TimeBudget::move_time(now, ms(50)).hard, ms(40));
        assert_eq!(TimeBudget::move_time(now, ms(4)).hard, ms(2));
        assert_eq!(TimeBudget::move_time(now, ms(0)).hard, ms(0));
    }

    #[test]
    fn clock_share() {
        let b = TimeBudget::from_clock(Instant::now(), ms(2_200), ms(0), None);
        assert_eq!(b.soft, ms(100));
        assert_eq!(b.hard, ms(290));
        let b = TimeBudget::from_clock(Instant::now(), ms(2_130), ms(100), None);
        assert_eq!(b.soft, ms(200));
    }

    #[test]
    fn easy_moves_are_quick_even_when_the_clock_caps_the_time() {
        let easy = Outlook {
            recapture: true,
            ..Outlook::default()
        };
        // Here the soft and the hard limit are the same.
        for (left, increment, moves) in [(1_000, 1_000, None), (2_000, 0, Some(1))] {
            let start = Instant::now() - ms(100);
            let b = TimeBudget::from_clock(start, ms(left), ms(increment), moves);
            assert_eq!(b.soft, b.hard);
            assert!(!b.allows_next_depth(easy));
        }
        let start = Instant::now() - ms(100);
        let b = TimeBudget::move_time(start, ms(1_000));
        assert!(b.allows_next_depth(easy));
    }

    #[test]
    fn spends_more_when_time_is_coming() {
        let soft = |moves| TimeBudget::from_clock(Instant::now(), ms(3_100), ms(0), moves).soft;
        assert_eq!(soft(Some(10)), ms(300));
        assert_eq!(soft(Some(1)), ms(1_500));
        // Far away is the same as never.
        assert_eq!(soft(Some(80)), soft(None));
    }

    #[test]
    fn never_plans_past_the_clock() {
        for left in [0, 1, 5, 10, 20, 100, 1_000, 60_000] {
            for inc in [0, 10, 1_000, 10_000] {
                for moves in [None, Some(0), Some(1), Some(5), Some(200)] {
                    let b = TimeBudget::from_clock(Instant::now(), ms(left), ms(inc), moves);
                    assert!(b.soft <= b.hard, "{left}+{inc} {moves:?}");
                    assert!(b.hard <= ms(left) / 2, "{left}+{inc} {moves:?}");
                }
            }
        }
    }

    #[test]
    fn clock_lasts_a_long_game() {
        // The worst case: every move uses its hard limit and loses
        // another millisecond on the way to the GUI.
        for start in [1_000, 3_000, 15_000, 60_000] {
            let mut left = ms(start);
            for mv in 1..=120 {
                let b = TimeBudget::from_clock(Instant::now(), left, ms(0), None);
                let spent = b.hard + ms(1);
                assert!(spent < left, "{start} ms: lost on time at move {mv}");
                left -= spent;
            }
        }
    }

    #[test]
    fn easy_moves_take_less_time() {
        let hard_choice = Outlook::default();
        let settled = Outlook {
            stable_depths: 9,
            ..hard_choice
        };
        let one_sided = Outlook {
            effort: 95,
            ..settled
        };
        let recapture = Outlook {
            recapture: true,
            ..one_sided
        };
        let trouble = Outlook {
            score_dropped: true,
            ..hard_choice
        };
        let order = [trouble, hard_choice, settled, one_sided, recapture];
        assert!(order.is_sorted_by(|a, b| a.scale() > b.scale()));
    }

    #[test]
    fn stops_between_depths() {
        // Same best move for six depths: about half the plain soft limit,
        // which is 21 seconds here.
        let settled = Outlook {
            stable_depths: 6,
            ..Outlook::default()
        };
        let after = |spent| {
            let start = Instant::now() - ms(spent);
            TimeBudget::from_clock(start, ms(440_100), ms(0), None)
        };
        assert!(after(5_000).allows_next_depth(settled));
        assert!(!after(15_000).allows_next_depth(settled));
        assert!(after(15_000).allows_next_depth(Outlook::default()));
        // Past the hard limit of a minute there is no question.
        assert!(!after(70_000).allows_next_depth(Outlook::default()));
        assert!(after(70_000).out_of_time());
        let empty = TimeBudget::from_clock(Instant::now(), ms(0), ms(0), None);
        assert!(!empty.allows_next_depth(Outlook::default()));
        assert!(empty.out_of_time());
    }
}
