//! Runs the real program and talks to it the way a GUI does.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::thread;
use std::time::{Duration, Instant};

use mayfly::board::Board;
use mayfly::types::PieceKind;

struct Engine {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
}

impl Engine {
    fn start(path: &str) -> Engine {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("can't start the engine");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let (sender, lines) = channel();
        thread::spawn(move || {
            for line in stdout.lines().map_while(Result::ok) {
                if sender.send(line).is_err() {
                    break;
                }
            }
        });
        Engine {
            child,
            stdin,
            lines,
        }
    }

    fn ours() -> Engine {
        Engine::start(env!("CARGO_BIN_EXE_mayfly"))
    }

    fn send(&mut self, command: &str) {
        writeln!(self.stdin, "{command}").expect("the engine is gone");
    }

    fn send_bytes(&mut self, bytes: &[u8]) {
        self.stdin.write_all(bytes).expect("the engine is gone");
    }

    /// Waits for a line starting with `start` and returns the rest of it.
    fn wait_for(&self, start: &str) -> String {
        loop {
            let line = self
                .lines
                .recv_timeout(Duration::from_secs(10))
                .unwrap_or_else(|_| panic!("no '{start}' from the engine"));
            if let Some(rest) = line.strip_prefix(start) {
                return rest.trim().to_string();
            }
        }
    }

    /// Waits for the engine's move, and the reply it expects if it says so.
    fn best_move(&self) -> (String, Option<String>) {
        let line = self.wait_for("bestmove");
        let mut words = line.split_whitespace();
        let mv = words.next().expect("no move").to_string();
        let ponder = words.next() == Some("ponder");
        (mv, words.next().filter(|_| ponder).map(str::to_string))
    }

    fn is_quiet_for(&self, time: Duration) -> bool {
        let end = Instant::now() + time;
        while let Ok(line) = self
            .lines
            .recv_timeout(end.saturating_duration_since(Instant::now()))
        {
            if line.starts_with("bestmove") {
                return false;
            }
        }
        true
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.child.kill().ok();
        self.child.wait().ok();
    }
}

#[test]
fn survives_strange_characters() {
    let mut engine = Engine::ours();
    engine.send_bytes(b"setoption name BookFile value Espa\xf1a.bin\n");
    engine.send("isready");
    engine.wait_for("readyok");
}

#[test]
fn handshake() {
    let mut engine = Engine::ours();
    engine.send("uci");
    engine.wait_for("id name");
    engine.wait_for("uciok");
    engine.send("setoption name Hash value 16");
    engine.send("isready");
    engine.wait_for("readyok");
    engine.send("ucinewgame");
    engine.send("position startpos moves e2e4");
    engine.send("go depth 3");
    let (mv, ponder) = engine.best_move();
    let mut board = Board::startpos();
    board.make_move(board.parse_move("e2e4").unwrap());
    board.make_move(board.parse_move(&mv).expect("illegal move"));
    let ponder = ponder.expect("no ponder move");
    assert!(board.parse_move(&ponder).is_some(), "{mv} {ponder}");
    engine.send("quit");
    assert!(engine.child.wait().unwrap().success());
}

/// `mayfly bench` ends by itself, and always visits the same positions.
#[test]
fn bench() {
    let run = || {
        let output = Command::new(env!("CARGO_BIN_EXE_mayfly"))
            .arg("bench")
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(output.status.success());
        let text = String::from_utf8(output.stdout).unwrap();
        let words: Vec<&str> = text.lines().last().unwrap().split(' ').collect();
        assert_eq!((words[1], words[3]), ("nodes", "nps"), "{text}");
        words[0].parse::<u64>().unwrap()
    };
    assert_eq!(run(), run());
}

#[test]
fn opening_book() {
    // One entry: 1. a4 from the starting position.
    let mut entry = 0x463b96181691fc9c_u64.to_be_bytes().to_vec();
    entry.extend([0x02, 0x18, 0, 1, 0, 0, 0, 0]);
    let path = std::env::temp_dir().join(format!("mayfly book {}.bin", std::process::id()));
    std::fs::write(&path, entry).unwrap();

    let mut engine = Engine::ours();
    engine.send(&format!("setoption name BookFile value {}", path.display()));
    engine.send("setoption name OwnBook value true");
    engine.send("position startpos");
    engine.send("go wtime 1000 btime 1000");
    assert_eq!(engine.best_move(), ("a2a4".to_string(), None));
    // Not in the book.
    engine.send("position startpos moves a2a4");
    engine.send("go movetime 20");
    engine.wait_for("info depth");
    engine.best_move();
    // Analysis, and with the book turned off.
    engine.send("position startpos");
    engine.send("go depth 4");
    assert_ne!(engine.best_move().0, "a2a4");
    engine.send("setoption name OwnBook value false");
    engine.send("go movetime 20");
    assert_ne!(engine.best_move().0, "a2a4");
    std::fs::remove_file(&path).ok();
}

#[test]
fn endgame_tables() {
    let mut engine = Engine::ours();
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tables");
    engine.send(&format!("setoption name SyzygyPath value {folder}"));
    engine.wait_for("info string found 5 endgame tables with up to 3 pieces");
    // They stay when the table gets another size.
    engine.send("setoption name Hash value 2");
    engine.send("setoption name OwnBook value false");
    // Taking the rook leaves a pawn that wins, and one ply later the search
    // knows for sure.
    engine.send("position fen 7k/8/8/8/8/8/1P1r4/2K5 w - - 0 1");
    engine.send("go depth 2");
    let line = engine.wait_for("info depth 2");
    assert!(line.contains("score cp 289"), "{line}");
    assert_eq!(engine.best_move().0, "c1d2");
    // An empty path switches them off.
    engine.send("setoption name SyzygyPath value <empty>");
    engine.send("go depth 2");
    let line = engine.wait_for("info depth 2");
    assert!(!line.contains("score cp 289"), "{line}");
}

#[test]
fn infinite_search_waits_for_stop() {
    let mut engine = Engine::ours();
    // The second one is mate in one: found at once, but the answer still
    // has to wait.
    for position in ["startpos", "fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"] {
        engine.send(&format!("position {position}"));
        engine.send("go infinite");
        assert!(
            engine.is_quiet_for(Duration::from_millis(200)),
            "{position}"
        );
        engine.send("isready");
        engine.wait_for("readyok");
        engine.send("stop");
        engine.wait_for("bestmove");
    }
    // Nothing to stop: no second answer.
    engine.send("stop");
    assert!(engine.is_quiet_for(Duration::from_millis(50)));
    engine.send("go infinite");
    engine.send("quit");
    assert!(engine.child.wait().unwrap().success());
}

#[test]
fn pondering() {
    let mut engine = Engine::ours();
    // Starting up takes a moment, which shouldn't count.
    engine.send("isready");
    engine.wait_for("readyok");
    let wait = Duration::from_millis(200);
    // The others have nothing left to search: one legal move, and mate in
    // one. The answer still has to wait.
    for position in [
        "startpos moves e2e4 e7e5",
        "fen 7k/8/8/8/8/8/6q1/7K w - - 0 1",
        "fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1",
    ] {
        for end in ["ponderhit", "stop"] {
            engine.send(&format!("position {position}"));
            engine.send("go ponder wtime 1000 btime 1000 winc 10 binc 10");
            assert!(engine.is_quiet_for(wait), "{position}");
            // It has thought for longer than it ever would on its own
            // clock, so either way the move has to come at once.
            engine.send(end);
            let start = Instant::now();
            engine.best_move();
            assert!(start.elapsed() < wait / 2, "{position} {end}");
        }
    }
    // Without anything to ponder on it means nothing.
    engine.send("ponderhit");
    engine.send("go infinite");
    engine.send("ponderhit");
    assert!(engine.is_quiet_for(wait));
    engine.send("go ponder wtime 1000 btime 1000");
    engine.send("quit");
    assert!(engine.child.wait().unwrap().success());
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Outcome {
    Mate {
        winner: usize,
    },
    Stalemate,
    Repetition,
    FiftyMoves,
    BareKings,
    /// The player who ran out of time.
    TimeLoss(usize),
}

/// What counts as the same position: the FEN without the move counters.
fn position_id(board: &Board) -> String {
    let fen = board.to_fen();
    fen.split(' ').take(4).collect::<Vec<_>>().join(" ")
}

struct Finished {
    outcome: Outcome,
    plies: usize,
    /// The least time each player had left at any point.
    lowest_clock: [Duration; 2],
}

/// Plays one game, keeping the clocks like a GUI: from sending "go" until
/// the answer arrives.
fn play_game(
    players: &mut [Engine; 2],
    opening: &[String],
    clock: Duration,
    inc: Duration,
) -> Finished {
    let mut board = Board::startpos();
    let mut moves: Vec<String> = Vec::new();
    let mut seen = vec![position_id(&board)];
    for text in opening {
        board.make_move(board.parse_move(text).unwrap());
        moves.push(text.clone());
        seen.push(position_id(&board));
    }
    for engine in players.iter_mut() {
        engine.send("ucinewgame");
        // Starting the program isn't on the clock.
        engine.send("isready");
        engine.wait_for("readyok");
    }

    let mut left = [clock; 2];
    let mut lowest = [clock; 2];
    let outcome = loop {
        let side = moves.len() % 2;
        if board.legal_moves().is_empty() {
            break if board.in_check() {
                Outcome::Mate { winner: 1 - side }
            } else {
                Outcome::Stalemate
            };
        }
        if board.halfmove_clock >= 100 {
            break Outcome::FiftyMoves;
        }
        let id = position_id(&board);
        if seen.iter().filter(|&s| *s == id).count() >= 3 {
            break Outcome::Repetition;
        }
        if board.occupied() == board.kind(PieceKind::King) {
            break Outcome::BareKings;
        }

        let engine = &mut players[side];
        engine.send(&format!("position startpos moves {}", moves.join(" ")));
        engine.send(&format!(
            "go wtime {} btime {} winc {} binc {}",
            left[0].as_millis(),
            left[1].as_millis(),
            inc.as_millis(),
            inc.as_millis()
        ));
        let start = Instant::now();
        let (answer, _) = engine.best_move();
        let spent = start.elapsed();
        if spent > left[side] {
            break Outcome::TimeLoss(side);
        }
        left[side] -= spent;
        lowest[side] = lowest[side].min(left[side]);
        left[side] += inc;

        let mv = board
            .parse_move(&answer)
            .unwrap_or_else(|| panic!("illegal move {answer} after {}", moves.join(" ")));
        board.make_move(mv);
        moves.push(answer);
        seen.push(position_id(&board));
    };
    Finished {
        outcome,
        plies: moves.len(),
        lowest_clock: lowest,
    }
}

/// A few random legal moves, so that the games are not all the same.
fn random_opening(seed: u64, plies: usize) -> Vec<String> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut board = Board::startpos();
    let mut opening = Vec::new();
    while opening.len() < plies {
        let moves = board.legal_moves();
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let mv = moves[(state >> 32) as usize % moves.len()];
        opening.push(mv.to_string());
        board.make_move(mv);
        if board.legal_moves().is_empty() {
            // Mated already: start over.
            board = Board::startpos();
            opening.clear();
        }
    }
    opening
}

#[test]
fn plays_a_fast_game() {
    let mut players = [Engine::ours(), Engine::ours()];
    let clock = Duration::from_millis(1_000);
    let game = play_game(&mut players, &random_opening(1, 6), clock, Duration::ZERO);
    assert!(
        !matches!(game.outcome, Outcome::TimeLoss(_)),
        "{:?} after {} plies",
        game.outcome,
        game.plies
    );
}

/// A match at bullet speeds. Takes a minute or so:
///
/// ```sh
/// cargo test --release --test uci -- --ignored --nocapture
/// ```
///
/// Set OPPONENT to the path of another engine to play against that one,
/// GAMES to the number of games at each speed, and SPEED to something like
/// "500+0" (clock and increment in milliseconds) for just that speed.
#[test]
#[ignore]
fn never_loses_on_time() {
    let opponent = std::env::var("OPPONENT").ok();
    let games: u64 = std::env::var("GAMES").map_or(12, |n| n.parse().unwrap());
    let mut time_losses = 0;
    let speeds = std::env::var("SPEED").unwrap_or("500+0 1000+0 1000+10 3000+0".to_string());
    for speed in speeds.split_whitespace() {
        let (clock, inc) = speed.split_once('+').expect("SPEED is clock+increment");
        let (clock, inc): (u64, u64) = (clock.parse().unwrap(), inc.parse().unwrap());
        // Four games at a time, two engines each of which only one thinks.
        let workers: Vec<_> = (0..4u64)
            .map(|worker| {
                let opponent = opponent.clone();
                thread::spawn(move || {
                    let mut results = Vec::new();
                    for n in (worker..games).step_by(4) {
                        let other = match &opponent {
                            Some(path) => Engine::start(path),
                            None => Engine::ours(),
                        };
                        // Each opening is played twice, once with each color.
                        let ours = (n % 2) as usize;
                        let mut players = [Engine::ours(), other];
                        if ours == 1 {
                            players.swap(0, 1);
                        }
                        let opening = random_opening(n / 2 + 1, 6);
                        let (clock, inc) =
                            (Duration::from_millis(clock), Duration::from_millis(inc));
                        results.push((ours, play_game(&mut players, &opening, clock, inc)));
                    }
                    results
                })
            })
            .collect();
        let results: Vec<_> = workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect();

        let (mut wins, mut losses, mut draws) = (0, 0, 0);
        let (mut late, mut other_late) = (0, 0);
        let mut lowest = Duration::MAX;
        let mut longest = 0;
        for (ours, game) in &results {
            match game.outcome {
                Outcome::Mate { winner } if winner == *ours => wins += 1,
                Outcome::Mate { .. } => losses += 1,
                Outcome::TimeLoss(side) if side == *ours => late += 1,
                Outcome::TimeLoss(_) => other_late += 1,
                _ => draws += 1,
            }
            lowest = lowest.min(game.lowest_clock[*ours]);
            longest = longest.max(game.plies);
        }
        let count = |o: Outcome| results.iter().filter(|(_, g)| g.outcome == o).count();
        println!(
            "{clock}+{inc} ms: {wins} wins, {losses} losses, {draws} draws \
             ({} repetition, {} fifty moves), {late} lost on time, \
             {other_late} won on time, longest {longest} plies, lowest clock {lowest:?}",
            count(Outcome::Repetition),
            count(Outcome::FiftyMoves),
        );
        time_losses += late;
        // Playing itself, the other side is this engine too.
        if opponent.is_none() {
            time_losses += other_late;
        }
    }
    assert_eq!(time_losses, 0);
}
