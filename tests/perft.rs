//! Perft against the standard test positions, with the published counts
//! from the Chess Programming Wiki (chessprogramming.org/Perft_Results).
//!
//! The quick test runs on every `cargo test`. The deep one takes a while
//! and is skipped unless asked for:
//!
//!     cargo test --release --test perft -- --ignored

use mayfly::board::Board;
use mayfly::perft::perft;

struct Case {
    name: &'static str,
    fen: &'static str,
    /// counts[i] is the node count at depth i + 1.
    counts: &'static [u64],
}

const CASES: &[Case] = &[
    Case {
        name: "start position",
        fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        counts: &[20, 400, 8_902, 197_281, 4_865_609, 119_060_324],
    },
    Case {
        name: "kiwipete",
        fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        counts: &[48, 2_039, 97_862, 4_085_603, 193_690_690],
    },
    Case {
        name: "position 3",
        fen: "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        counts: &[14, 191, 2_812, 43_238, 674_624, 11_030_083, 178_633_661],
    },
    Case {
        name: "position 4",
        fen: "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        counts: &[6, 264, 9_467, 422_333, 15_833_292],
    },
    Case {
        name: "position 4 mirrored",
        fen: "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        counts: &[6, 264, 9_467, 422_333, 15_833_292],
    },
    Case {
        name: "position 5",
        fen: "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        counts: &[44, 1_486, 62_379, 2_103_487, 89_941_194],
    },
    Case {
        name: "position 6",
        fen: "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        counts: &[46, 2_079, 89_890, 3_894_594, 164_075_551],
    },
];

/// Runs every case up to the deepest depth whose count is at most
/// `max_nodes`.
fn check(max_nodes: u64) {
    for case in CASES {
        let board = Board::from_fen(case.fen).unwrap();
        for (i, &expected) in case.counts.iter().enumerate() {
            if expected > max_nodes {
                break;
            }
            let depth = i as u32 + 1;
            assert_eq!(
                perft(&board, depth),
                expected,
                "{} at depth {depth}",
                case.name
            );
        }
    }
}

#[test]
fn perft_quick() {
    check(100_000);
}

#[test]
#[ignore = "slow, run with --release -- --ignored"]
fn perft_deep() {
    check(u64::MAX);
}
