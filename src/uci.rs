//! Talking to a chess GUI over the UCI protocol: plain text commands on
//! stdin, answers on stdout. A game looks like this:
//!
//! ```text
//! GUI:    uci                                 who are you?
//! engine: id name ... uciok
//! GUI:    isready                             finished loading?
//! engine: readyok
//! GUI:    ucinewgame
//! GUI:    position startpos moves e2e4
//! GUI:    go wtime 60000 btime 60000
//! engine: info depth 1 ...                    what it thinks so far
//! engine: bestmove e7e5
//! ```
//!
//! The GUI sends the whole game again with "position" before every move.
//! All the engine itself keeps between moves is the transposition table,
//! what it learnt about moves (see `history`) and about the network's errors
//! (see `correction`).
//!
//! The search runs on its own thread. This one only reads commands, so it
//! can react to "stop" or "isready" while the engine is thinking.
//!
//! With pondering, the GUI follows "bestmove e7e5 ponder g1f3" with the
//! position after g1f3 and "go ponder". If the opponent plays g1f3 it
//! sends "ponderhit", and otherwise "stop" and the real position.

use std::io::{self, BufRead, IsTerminal, Write};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::bench;
use crate::board::Board;
use crate::book::Book;
use crate::eval;
use crate::moves::Move;
use crate::nnue;
use crate::perft::divide;
use crate::psqt::{MAX_PHASE, Score};
use crate::search::{self, Control, Limits, Memory, SearchResult};
use crate::tables::Tables;
use crate::time::{self, TimeBudget};
use crate::tt::{self, TranspositionTable};
use crate::types::{Color, Square};

const HELP: &str = "\
commands:
  position startpos [moves e2e4 ...]
  position fen <fen> [moves e2e4 ...]
  go depth <n>      search n moves ahead, print the best move
  go nodes <n>      search n positions
  go movetime <ms>  think for at most this long
  go wtime <ms> btime <ms> [winc <ms>] [binc <ms>] [movestogo <n>]
                    think for a sensible share of the clock
  go infinite       think until 'stop'
  go ponder ...     the same, but only counts the time from 'ponderhit' on
  ponderhit  the opponent played the expected move
  stop       stop thinking and print the best move
  perft <depth>
  bench      test how fast this computer searches
  eval       show the static evaluation
  d          show the board
  quit
from a GUI: uci, isready, ucinewgame, setoption name <option> value <value>";

/// Shown to people who start Mayfly by itself, for example with a double
/// click.
const HINT: &str = "\
Mayfly works, but it has no board of its own. To play against it, add this
file as a UCI engine to a chess program such as Cute Chess, Arena or
En Croissant.

You can also type commands here: 'bench' tests the speed, 'help' lists the
others and 'quit' closes Mayfly.";

/// Reads and answers commands until "quit" or the end of the input. With
/// `mayfly bench` it only runs the speed test.
pub fn run() {
    // Read the network now rather than on the first move's clock.
    nnue::prepare();
    println!("Mayfly Blitz {}", env!("CARGO_PKG_VERSION"));
    if std::env::args().nth(1).as_deref() == Some("bench") {
        bench::run();
        return;
    }
    if io::stdin().is_terminal() {
        println!("{HINT}");
    }

    // Every search locks the memory until it's done, and there is only one
    // search at a time, so nobody ever waits for it.
    let memory = Arc::new(Mutex::new(Memory::new(tt::DEFAULT_MB)));
    let mut game = Game::new();
    let mut running: Option<Search> = None;
    let mut book = Book::built_in();
    let mut use_book = false;
    let mut overhead = time::OVERHEAD;
    for line in io::stdin().lock().split(b'\n') {
        let Ok(line) = line else { break };
        // Paths can come in any encoding. That's no reason to stop.
        let line = String::from_utf8_lossy(&line);
        let line = line.as_ref();
        // The GUI's clock is already running, so ours starts here too.
        let received = Instant::now();
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            [] => {}
            ["uci"] => {
                println!("id name Mayfly Blitz {}", env!("CARGO_PKG_VERSION"));
                println!("id author Pablo");
                println!(
                    "option name Hash type spin default {} min 1 max {}",
                    tt::DEFAULT_MB,
                    tt::MAX_MB
                );
                println!(
                    "option name Threads type spin default 1 min 1 max {}",
                    search::MAX_THREADS
                );
                // Only tells the GUI that we can. It decides when to ponder.
                println!("option name Ponder type check default false");
                println!("option name OwnBook type check default false");
                println!("option name BookFile type string default <empty>");
                println!("option name SyzygyPath type string default <empty>");
                println!(
                    "option name Move Overhead type spin default {} min 0 max 5000",
                    time::OVERHEAD.as_millis()
                );
                println!("uciok");
            }
            ["isready"] => println!("readyok"),
            ["ucinewgame"] => {
                stop(&mut running);
                game = Game::new();
                memory.lock().unwrap().clear();
            }
            ["position", rest @ ..] => match Game::parse(rest) {
                Ok(g) => game = g,
                Err(e) => println!("info string error: {e}"),
            },
            ["go", rest @ ..] => {
                match parse_go(rest, game.board.side_to_move, received, overhead) {
                    Ok(go) => {
                        stop(&mut running);
                        if use_book
                            && go.is_game_move()
                            && let Some(mv) = book.pick(&game.board)
                        {
                            println!("info string book move");
                            println!("bestmove {mv}");
                            continue;
                        }
                        running = Some(Search::start(&game, go, received, &memory));
                    }
                    Err(e) => println!("info string error: {e}"),
                }
            }
            ["stop"] => stop(&mut running),
            ["ponderhit"] => {
                if let Some(search) = &running {
                    search.ponder_hit();
                }
            }
            ["quit"] => {
                stop(&mut running);
                return;
            }
            ["setoption", "name", name, "value", value] if name.eq_ignore_ascii_case("hash") => {
                match value.parse() {
                    Ok(megabytes) => {
                        stop(&mut running);
                        memory.lock().unwrap().set_table_size(megabytes);
                    }
                    Err(_) => println!("info string error: Hash must be a number"),
                }
            }
            ["setoption", "name", name, "value", value] if name.eq_ignore_ascii_case("threads") => {
                match value.parse() {
                    Ok(count) => {
                        stop(&mut running);
                        memory.lock().unwrap().set_threads(count);
                    }
                    Err(_) => println!("info string error: Threads must be a number"),
                }
            }
            ["setoption", "name", a, b, "value", value]
                if a.eq_ignore_ascii_case("move") && b.eq_ignore_ascii_case("overhead") =>
            {
                match value.parse::<u64>() {
                    Ok(ms) => overhead = Duration::from_millis(ms.min(5_000)),
                    Err(_) => println!("info string error: Move Overhead must be a number"),
                }
            }
            ["setoption", "name", name, "value", value] if name.eq_ignore_ascii_case("ownbook") => {
                use_book = value.eq_ignore_ascii_case("true");
            }
            ["setoption", "name", name, "value", ..] if name.eq_ignore_ascii_case("bookfile") => {
                match path_in(line) {
                    None => book = Book::built_in(),
                    Some(path) => match Book::open(path) {
                        Ok(b) => book = b,
                        Err(e) => println!("info string error: can't read {path}: {e}"),
                    },
                }
            }
            ["setoption", "name", name, "value", ..] if name.eq_ignore_ascii_case("syzygypath") => {
                stop(&mut running);
                let tables = path_in(line).map(Tables::open);
                if let Some(tables) = &tables {
                    println!(
                        "info string found {} endgame tables with up to {} pieces",
                        tables.count(),
                        tables.largest()
                    );
                }
                memory.lock().unwrap().tables = tables.map(Arc::new);
            }
            // No other options and no debug mode.
            ["setoption" | "debug", ..] => {}

            // Not part of UCI, for use by hand.
            ["d"] => println!("{}\nFEN: {}", game.board, game.board.to_fen()),
            ["perft", depth] => match depth.parse() {
                Ok(depth) => run_perft(&game.board, depth),
                Err(_) => println!("info string error: depth must be a number"),
            },
            ["bench"] => {
                stop(&mut running);
                bench::run();
            }
            ["eval"] => print_eval(&game.board),
            ["help"] => println!("{HELP}"),
            _ => println!("info string unknown command: {line} (try 'help')"),
        }
    }

    // The input ended without "quit", e.g. because it came from a file.
    // Let the last search finish, unless it never would.
    if let Some(search) = running {
        if search.infinite || search.control.pondering() {
            search.stop();
        } else {
            search.thread.join().ok();
        }
    }
}

/// The path in a "setoption" command, if it isn't empty. Not from the single
/// words, because it may have spaces.
fn path_in(line: &str) -> Option<&str> {
    let (_, path) = line.split_once(" value ")?;
    let path = path.trim();
    (!path.is_empty() && path != "<empty>").then_some(path)
}

/// The current position, and how the game got there.
struct Game {
    board: Board,
    /// Keys of all the positions before the current one.
    history: Vec<u64>,
    /// Where the last move captured something, if it did.
    captured_on: Option<Square>,
}

impl Game {
    fn new() -> Game {
        Game {
            board: Board::startpos(),
            history: Vec::new(),
            captured_on: None,
        }
    }

    /// Parses the arguments of a "position" command.
    fn parse(args: &[&str]) -> Result<Game, String> {
        let moves_at = args
            .iter()
            .position(|&w| w == "moves")
            .unwrap_or(args.len());
        let (setup, moves) = args.split_at(moves_at);

        let mut game = Game::new();
        match setup {
            ["startpos"] => {}
            ["fen", fen @ ..] => {
                game.board = Board::from_fen(&fen.join(" ")).map_err(|e| e.to_string())?;
            }
            _ => return Err("expected 'startpos' or 'fen <fen>'".to_string()),
        }

        for text in moves.iter().skip(1) {
            let mv = game
                .board
                .parse_move(text)
                .ok_or_else(|| format!("illegal move {text}"))?;
            game.history.push(game.board.hash());
            game.board.make_move(mv);
            game.captured_on = mv.is_capture().then_some(mv.to());
        }
        Ok(game)
    }
}

/// What a "go" command asks for.
#[derive(Debug)]
struct Go {
    limits: Limits,
    /// Don't answer before "stop", even when there is nothing left to
    /// search.
    infinite: bool,
    /// Don't answer before "ponderhit" or "stop".
    ponder: bool,
}

impl Go {
    /// Whether this is a move in a game, and not analysis or pondering.
    /// Only those come from the book.
    fn is_game_move(&self) -> bool {
        self.limits.budget.is_some() && !self.infinite && !self.ponder
    }
}

/// Parses the arguments of a "go" command. `overhead` is the time that goes
/// by between our move and the moment the GUI stops the clock.
fn parse_go(
    args: &[&str],
    side: Color,
    received: Instant,
    overhead: Duration,
) -> Result<Go, String> {
    let mut limits = Limits::depth(search::MAX_DEPTH);
    let mut limited = false;
    // UCI doesn't say what a bare "go" means; engines take it as infinite.
    let mut infinite = args.is_empty();
    let mut ponder = false;
    let mut move_time = None;
    let mut moves_to_go = None;
    // Time left and increment, by color.
    let mut left = [None; 2];
    let mut increment = [Duration::ZERO; 2];

    let mut args = args.iter();
    while let Some(&name) = args.next() {
        match name {
            "ponder" => {
                ponder = true;
                continue;
            }
            "infinite" => {
                infinite = true;
                continue;
            }
            "depth" | "nodes" | "movetime" | "wtime" | "btime" | "winc" | "binc" | "movestogo" => {}
            // The protocol says to skip anything unknown.
            _ => continue,
        }
        let value: i64 = args
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("{name} needs a number"))?;
        // Some GUIs send a negative clock when a player is out of time.
        let value = value.max(0) as u64;
        let time = Duration::from_millis(value);
        match name {
            "depth" => {
                limits.depth = value.clamp(1, search::MAX_DEPTH as u64) as u32;
                limited = true;
            }
            "nodes" => {
                limits.nodes = Some(value);
                limited = true;
            }
            "movetime" => move_time = Some(time),
            "wtime" => left[Color::White.index()] = Some(time),
            "btime" => left[Color::Black.index()] = Some(time),
            "winc" => increment[Color::White.index()] = time,
            "binc" => increment[Color::Black.index()] = time,
            _ => moves_to_go = Some(value.min(1_000) as u32),
        }
    }

    if infinite {
        return Ok(Go {
            limits,
            infinite,
            ponder,
        });
    }
    // What goes beyond the usual delay is lost on every move, so it's as if
    // we never had it.
    let extra = overhead.saturating_sub(time::OVERHEAD);
    let usable = |time: Duration| time.saturating_sub(extra);
    limits.budget = match (move_time, left[side.index()]) {
        (Some(time), _) => Some(TimeBudget::move_time(received, usable(time))),
        (None, Some(left)) => Some(TimeBudget::from_clock(
            received,
            usable(left),
            usable(increment[side.index()]),
            moves_to_go,
        )),
        (None, None) => None,
    };
    if !limited && limits.budget.is_none() {
        return Err("go needs a limit, the side to move's clock or 'infinite'".to_string());
    }
    Ok(Go {
        limits,
        infinite,
        ponder,
    })
}

/// A search on its own thread. It prints its own answer.
struct Search {
    control: Arc<Control>,
    infinite: bool,
    thread: JoinHandle<()>,
}

impl Search {
    fn start(game: &Game, mut go: Go, received: Instant, memory: &Arc<Mutex<Memory>>) -> Search {
        let control = Arc::new(Control::new());
        control.pondering.store(go.ponder, Ordering::Relaxed);
        let infinite = go.infinite;
        go.limits.captured_on = game.captured_on;
        let board = game.board.clone();
        let history = game.history.clone();
        let steering = Arc::clone(&control);
        let memory = Arc::clone(memory);
        let thread = thread::spawn(move || {
            let report = |result: &SearchResult| send(&info(result, received.elapsed()));
            let mut memory = memory.lock().unwrap();
            let result =
                search::deepen(&board, &history, go.limits, &mut memory, &steering, report);
            // park() may also return for no reason, so check each time.
            while (infinite || steering.pondering()) && !steering.stopped() {
                thread::park();
            }
            match result.best_move {
                Some(mv) => match expected_reply(&board, mv, &memory.table) {
                    Some(reply) => send(&format!("bestmove {mv} ponder {reply}")),
                    None => send(&format!("bestmove {mv}")),
                },
                None => send("bestmove (none)"),
            }
        });
        Search {
            control,
            infinite,
            thread,
        }
    }

    /// The opponent played the move we were pondering on.
    fn ponder_hit(&self) {
        self.control.pondering.store(false, Ordering::Relaxed);
        self.thread.thread().unpark();
    }

    /// Ends the search and waits until it has printed its move.
    fn stop(self) {
        self.control.stop.store(true, Ordering::Relaxed);
        self.thread.thread().unpark();
        self.thread.join().ok();
    }
}

fn stop(running: &mut Option<Search>) {
    if let Some(search) = running.take() {
        search.stop();
    }
}

/// What the opponent will probably answer to `mv`, if the table knows.
fn expected_reply(board: &Board, mv: Move, tt: &TranspositionTable) -> Option<Move> {
    let mut next = board.clone();
    next.make_move(mv);
    let reply = tt.get(next.hash(), 0)?.best_move?;
    next.legal_moves().contains(&reply).then_some(reply)
}

/// Prints a line. Unlike println! it doesn't panic if the GUI is gone.
fn send(line: &str) {
    let mut out = io::stdout().lock();
    writeln!(out, "{line}").and_then(|_| out.flush()).ok();
}

/// The "info" line for a finished depth.
fn info(result: &SearchResult, elapsed: Duration) -> String {
    let score = match search::mate_in(result.score) {
        Some(n) => format!("mate {n}"),
        None => format!("cp {}", result.score),
    };
    let nps = (result.nodes as f64 / elapsed.as_secs_f64().max(1e-6)) as u64;
    let mut line = format!(
        "info depth {} score {score} nodes {} nps {nps} time {}",
        result.depth,
        result.nodes,
        elapsed.as_millis()
    );
    if let Some(mv) = result.best_move {
        line += &format!(" pv {mv}");
    }
    line
}

fn run_perft(board: &Board, depth: u32) {
    let start = Instant::now();
    let split = divide(board, depth);
    let nodes: u64 = split.iter().map(|(_, n)| n).sum();
    let elapsed = start.elapsed();

    for (mv, n) in &split {
        println!("{mv}: {n}");
    }
    println!("Nodes searched: {nodes}");

    // Timing goes to stderr so stdout stays in the standard format.
    let secs = elapsed.as_secs_f64();
    let nps = if secs > 0.0 {
        (nodes as f64 / secs) as u64
    } else {
        0
    };
    eprintln!("time: {:.3}s, {nps} nodes/s", secs);
}

fn print_eval(board: &Board) {
    let parts = eval::eval_parts(board);
    let row = |name: &str, [white, black]: [Score; 2]| {
        println!(
            "{name:<10} {:7} {:7}   {:7} {:7}",
            white.middlegame(),
            white.endgame(),
            black.middlegame(),
            black.endgame()
        );
    };
    println!("              white             black");
    println!("           opening  ending   opening  ending");
    row("material", parts.material);
    row("squares", parts.squares);
    row("pawns", parts.pawns);
    row("mobility", parts.mobility);
    row("cover", parts.pawn_cover);
    row("bonuses", parts.bonuses);
    println!("mop-up     {:15}   {:15}", parts.mop_up[0], parts.mop_up[1]);
    println!("phase: {} of {MAX_PHASE} (0 is all endgame)", parts.phase);
    println!("score by these rules:  {:5}", eval::evaluate(board));
    println!("score by the network: {:6}", nnue::evaluate(board));
    println!("Both are for the side to move. The network is what counts, unless a");
    println!("side has only its king left.");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn go(args: &str) -> Result<Go, String> {
        let words: Vec<&str> = args.split_whitespace().collect();
        parse_go(&words, Color::White, Instant::now(), time::OVERHEAD)
    }

    #[test]
    fn go_options() {
        let depth = go("depth 7").unwrap();
        assert_eq!(depth.limits.depth, 7);
        assert!(depth.limits.budget.is_none() && !depth.infinite);
        assert_eq!(go("nodes 5000").unwrap().limits.nodes, Some(5_000));
        assert!(
            go("wtime 1000 btime 1000 movestogo 5")
                .unwrap()
                .limits
                .budget
                .is_some()
        );
        assert!(go("infinite").unwrap().infinite);
        assert!(go("").unwrap().infinite);
        // Unknown options are skipped.
        assert_eq!(go("depth 3 foo 4").unwrap().limits.depth, 3);
        let ponder = go("ponder wtime 1000 btime 1000").unwrap();
        assert!(ponder.ponder && ponder.limits.budget.is_some());
    }

    #[test]
    fn bad_go() {
        assert!(go("depth").is_err());
        assert!(go("depth x").is_err());
        // Only the opponent's clock.
        assert!(go("btime 1000").is_err());
    }

    #[test]
    fn position_keeps_the_history() {
        let game = Game::parse(&["startpos", "moves", "g1f3", "g8f6", "f3g1", "f6g8"]).unwrap();
        assert_eq!(game.history.len(), 4);
        assert_eq!(game.history[0], game.board.hash());
        assert!(Game::parse(&["startpos", "moves", "e2e5"]).is_err());
        assert!(Game::parse(&["e2e4"]).is_err());
    }
}
