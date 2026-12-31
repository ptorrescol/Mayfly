//! A quick speed test: `mayfly bench` in a terminal, or `bench` as a command.
//!
//! It searches the same few positions to the same depth every time. So the
//! number of positions it visits is the same on every computer, and a
//! different one means that something is wrong with the program or that it is
//! another version. Only the speed depends on the computer.

use std::time::{Duration, Instant};

use crate::board::Board;
use crate::search::{self, Control, Limits, Memory};

/// One position per line. Releases are built with the same ones.
const POSITIONS: &str = include_str!("../.github/positions.txt");
const DEPTH: u32 = 18;
/// Fixed, because the size of the table changes what the search does.
const TABLE_MB: usize = 16;

/// Runs the test and prints the result.
pub fn run() {
    let mut nodes = 0;
    let mut time = Duration::ZERO;
    for fen in POSITIONS.lines() {
        let board = Board::from_fen(fen).expect("a wrong position in the list");
        let mut memory = Memory::new(TABLE_MB);
        let start = Instant::now();
        let limits = Limits::depth(DEPTH);
        let result = search::deepen(&board, &[], limits, &mut memory, &Control::new(), |_| {});
        time += start.elapsed();
        nodes += result.nodes;
        println!("{fen}: {} nodes", result.nodes);
    }
    let speed = (nodes as f64 / time.as_secs_f64().max(1e-6)) as u64;
    println!("{nodes} nodes {speed} nps");
}
