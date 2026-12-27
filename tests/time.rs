//! The engine must always answer with a legal move, and in time.

use std::time::{Duration, Instant};

use mayfly::board::Board;
use mayfly::search::{MAX_DEPTH, search_timed};
use mayfly::time::TimeBudget;

const FENS: [&str; 6] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    // Queens everywhere: capture sequences get very long.
    "q2k2q1/2q2n1P/4b3/q1p4Q/3N4/2Q5/Q2B2Q1/4K2Q w - - 0 1",
    // In check, with a single legal move.
    "7k/8/8/8/8/8/1r6/K6r w - - 0 1",
];

/// Unoptimized builds are many times slower between two looks at the
/// clock, so only release builds are held to the exact limit.
const SLACK: Duration = Duration::from_millis(if cfg!(debug_assertions) { 100 } else { 0 });

fn check(fen: &str, limit: Duration, budget: impl Fn(Instant) -> TimeBudget) {
    let board = Board::from_fen(fen).unwrap();
    let start = Instant::now();
    let result = search_timed(&board, MAX_DEPTH, budget(start));
    let elapsed = start.elapsed();
    let mv = result.best_move.expect("no move");
    assert!(board.legal_moves().contains(&mv), "{fen}: illegal {mv}");
    assert!(elapsed <= limit + SLACK, "{fen}: {elapsed:?} of {limit:?}");
}

// One test, so that nothing else is using the CPU while it runs.
#[test]
fn legal_move_within_the_limit() {
    mayfly::attacks::init();
    mayfly::nnue::prepare();
    for fen in FENS {
        for ms in [5, 10, 50, 200] {
            let time = Duration::from_millis(ms);
            check(fen, time, |start| TimeBudget::move_time(start, time));
            check(fen, time, |start| {
                TimeBudget::from_clock(start, time, Duration::ZERO, None)
            });
            // An increment bigger than the clock can't be spent early.
            check(fen, time, |start| {
                TimeBudget::from_clock(start, time, Duration::from_secs(1), None)
            });
        }
        // No time at all still has to give a move.
        check(fen, Duration::from_millis(5), |start| {
            TimeBudget::move_time(start, Duration::ZERO)
        });
    }
}
