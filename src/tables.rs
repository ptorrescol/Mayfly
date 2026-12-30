//! Endgame tables: with only a few pieces left, somebody has already worked
//! out the result of every possible position, by starting from all the
//! checkmates and going backwards. This looks those results up.
//!
//! The files are Ronald de Man's "Syzygy" tables, which most engines use.
//! They don't come with Mayfly: all positions with up to five pieces, kings
//! included, take about 1 GB. For every set of pieces there are two files:
//!
//! - `KRPvKR.rtbw` says who wins ("WDL": win, draw, loss). It is used
//!   everywhere in the search.
//! - `KRPvKR.rtbz` says how many moves it takes to the next capture or pawn
//!   move ("DTZ": distance to zero, because those set the fifty-move clock
//!   back to zero). It is used for the position on the board, so that a won
//!   game really gets won before the fifty moves are over.
//!
//! How a lookup works. All positions with the same pieces are numbered
//! without gaps (see `Part::number`), and the file is a long list with the
//! result for each number. Turning or mirroring the board changes nothing
//! about the result, so of all the positions that look alike only one is
//! numbered. The list is compressed. It is cut into blocks of a few dozen
//! bytes that can each be read on their own (see `Packed::get`), so a lookup
//! only touches a tiny part of the file.
//!
//! To make them compress better, the files are allowed to be wrong wherever
//! a capture does at least as well as what they say. So the captures always
//! have to be tried first.
//!
//! What the files look like inside I learnt from Fathom, by basil and Jon
//! Dart, and its translation Pyrrhic, both under the MIT license.

use std::fs;
use std::path::Path;

use crate::board::Board;
use crate::mapping::Mapping;
use crate::moves::Move;
use crate::types::{Color, PieceKind};

/// The most pieces a table can have, kings included. The format can do
/// seven, but those files take 17 terabytes.
const MAX_MEN: usize = 6;

/// How a game ends with the best play by both sides, for the side to move.
/// The two in the middle would be a win or a loss, but take so long that the
/// other side can claim a draw by the fifty-move rule.
pub type Outcome = i32;
pub const WIN: Outcome = 2;
pub const LATE_WIN: Outcome = 1;
pub const DRAW: Outcome = 0;
pub const LATE_LOSS: Outcome = -1;
pub const LOSS: Outcome = -2;

/// The lowest number of plies to the next capture or pawn move that goes
/// with each outcome. Wins that come too late start after move fifty.
fn plies_at_least(outcome: Outcome) -> i32 {
    [-1, -101, 0, 101, 1][(outcome + 2) as usize]
}

/// How good a root move is, see `Tables::rank`. This one always wins.
const SURE_WIN: i32 = 1_000;

/// All the tables that were found.
pub struct Tables {
    sets: Vec<Set>,
    /// Which set belongs to which pieces, see `signature`. 0 for none, and
    /// otherwise one more than twice the index in `sets`, plus one if the
    /// colors are the other way round.
    index: Vec<u16>,
    largest: u32,
}

/// The tables for one set of pieces.
struct Set {
    outcome: Table,
    distance: Option<Table>,
}

impl Tables {
    /// Opens all the tables in these folders, separated by ";" on Windows
    /// and ":" elsewhere. Files that aren't right are left out.
    pub fn open(folders: &str) -> Tables {
        let mut tables = Tables {
            sets: Vec::new(),
            index: vec![0; 11usize.pow(MAX_MEN as u32 - 2)],
            largest: 0,
        };
        for folder in std::env::split_paths(folders) {
            let Ok(files) = fs::read_dir(folder) else {
                continue;
            };
            for file in files.flatten() {
                tables.add(&file.path());
            }
        }
        tables
    }

    /// Opens one `.rtbw` file, and the `.rtbz` file next to it.
    fn add(&mut self, path: &Path) -> Option<()> {
        if path.extension()? != "rtbw" {
            return None;
        }
        let (white, black) = path.file_stem()?.to_str()?.split_once('v')?;
        let pieces = [counts(white)?, counts(black)?];
        let men: u8 = 2 + pieces.iter().flatten().sum::<u8>();
        if !(3..=MAX_MEN as u8).contains(&men) {
            return None;
        }
        let same = signature(&pieces);
        let turned = signature(&[pieces[1], pieces[0]]);
        if self.index[same] != 0 {
            return None;
        }
        let distance = path.with_extension("rtbz");
        let set = Set {
            outcome: Table::open(path, Kind::Outcome, &pieces)?,
            distance: Table::open(&distance, Kind::Distance, &pieces),
        };
        self.sets.push(set);
        // If both sides have the same pieces, the first one counts.
        let index = 2 * self.sets.len() as u16 - 1;
        self.index[turned] = index + 1;
        self.index[same] = index;
        self.largest = self.largest.max(men as u32);
        Some(())
    }

    /// How many sets of pieces there are tables for.
    pub fn count(&self) -> usize {
        self.sets.len()
    }

    /// The most pieces there are tables for.
    pub fn largest(&self) -> u32 {
        self.largest
    }

    /// Whether there might be a table for this position. They don't know
    /// about castling.
    pub fn cover(&self, board: &Board) -> bool {
        board.occupied().count() <= self.largest && board.castling.0 == 0
    }

    /// The result of the position, if the last move was a capture or a pawn
    /// move. Otherwise a win may come too late for the fifty-move rule. None
    /// if there is no table for it.
    pub fn outcome(&self, board: &Board) -> Option<Outcome> {
        self.outcome_and_zeroing(board).map(|(outcome, _)| outcome)
    }

    /// Also says whether a capture or an en passant gets that result.
    fn outcome_and_zeroing(&self, board: &Board) -> Option<(Outcome, bool)> {
        // The tables don't know about en passant either. So it counts apart,
        // because what they say is about the position without it.
        let mut best = LOSS - 1;
        let mut en_passant = LOSS - 1;
        for mv in captures(board) {
            let after = after(board, mv);
            let outcome = -self.outcome_between(&after, LOSS, -best)?;
            if outcome == WIN {
                return Some((WIN, true));
            }
            if mv.is_en_passant() {
                en_passant = en_passant.max(outcome);
            } else {
                best = best.max(outcome);
            }
        }
        let stored = self.stored_outcome(board)?;
        if en_passant > best {
            if en_passant > stored {
                return Some((en_passant, true));
            }
            best = en_passant;
        }
        if best >= stored {
            return Some((best, best > DRAW));
        }
        // The table may say it's stalemate, when there is an en passant.
        if en_passant >= LOSS
            && stored == DRAW
            && !board.in_check()
            && board.legal_moves().iter().all(|mv| mv.is_en_passant())
        {
            return Some((en_passant, true));
        }
        Some((stored, false))
    }

    /// Alpha-beta over the captures, without en passant.
    fn outcome_between(&self, board: &Board, mut alpha: i32, beta: i32) -> Option<Outcome> {
        for mv in captures(board) {
            let outcome = -self.outcome_between(&after(board, mv), -beta, -alpha)?;
            if outcome >= beta {
                return Some(outcome);
            }
            alpha = alpha.max(outcome);
        }
        Some(alpha.max(self.stored_outcome(board)?))
    }

    /// What the file says, which is only true if no capture is better.
    fn stored_outcome(&self, board: &Board) -> Option<Outcome> {
        if board.occupied().count() == 2 {
            return Some(DRAW);
        }
        let (set, turned) = self.find(board)?;
        match set.outcome.look_up(board, turned)? {
            Found::Value(value, _) => (0..=4).contains(&value).then_some(value - 2),
            Found::OtherSide => None,
        }
    }

    /// How many plies it takes to the next capture or pawn move, or to mate,
    /// if the winner hurries and the loser does the opposite. Below zero if
    /// the side to move loses, and 0 for a draw. If it's more than 100 it
    /// comes too late. It can be off by one ply. None without a table.
    pub fn distance(&self, board: &Board) -> Option<i32> {
        let (outcome, zeroing) = self.outcome_and_zeroing(board)?;
        if outcome == DRAW || zeroing {
            return Some(plies_at_least(outcome));
        }
        let moves = board.legal_moves();
        if outcome > DRAW {
            // Like the captures, winning pawn moves are not in the file.
            for &mv in &moves {
                if is_pawn_move(board, mv)
                    && !mv.is_capture()
                    && self.outcome(&after(board, mv))? == -outcome
                {
                    return Some(plies_at_least(outcome));
                }
            }
        }
        let (set, turned) = self.find(board)?;
        let table = set.distance.as_ref()?;
        if let Found::Value(value, (flags, map)) = table.look_up(board, turned)? {
            let plies = table.plies(value, flags, map, outcome)?;
            return Some(plies_at_least(outcome) + plies * outcome.signum());
        }
        // The file is only about positions with the other side to move, so
        // try all the moves.
        let mut best = if outcome > DRAW {
            i32::MAX
        } else {
            plies_at_least(outcome)
        };
        for &mv in &moves {
            if mv.is_capture() || is_pawn_move(board, mv) {
                continue;
            }
            let after = after(board, mv);
            let plies = -self.distance(&after)?;
            if plies == 1 && is_checkmate(&after) {
                best = 1;
            } else if outcome < DRAW {
                best = best.min(plies - 1);
            } else if plies > 0 {
                best = best.min(plies + 1);
            }
        }
        // Nothing wins, although it should. The file must be broken.
        (best != i32::MAX).then_some(best)
    }

    /// Which of the legal moves keep the result of the position on the
    /// board. If the win could still slip away, because the clock has been
    /// running for too long or because positions have started to `repeat`,
    /// it's only the fastest ones. None without tables.
    pub fn best_moves(&self, board: &Board, repeats: bool) -> Option<Vec<Move>> {
        if !self.cover(board) {
            return None;
        }
        let moves = board.legal_moves();
        let rank = |&mv: &Move| self.rank(&after(board, mv), board.halfmove_clock, repeats);
        let ranks: Vec<i32> = moves.iter().map(rank).collect::<Option<_>>()?;
        let best = ranks.iter().max()?;
        let kept = moves.iter().zip(&ranks).filter(|(_, rank)| *rank == best);
        Some(kept.map(|(&mv, _)| mv).collect())
    }

    /// How good it is to have reached this position: 0 for a draw, more is
    /// better. `clock` was the fifty-move clock before.
    fn rank(&self, after: &Board, clock: u32, repeats: bool) -> Option<i32> {
        let clock = clock as i32;
        let plies = if after.halfmove_clock == 0 {
            plies_at_least(-self.outcome(after)?)
        } else {
            let plies = -self.distance(after)?;
            if plies == 1 && is_checkmate(after) {
                1
            } else {
                plies + plies.signum()
            }
        };
        Some(match plies {
            0 => 0,
            1.. if plies + clock <= 99 && !repeats => SURE_WIN,
            1.. => SURE_WIN - (plies + clock),
            // A loss is a loss, unless the fifty moves are within reach.
            _ if -plies * 2 + clock < 100 => -SURE_WIN,
            _ => -SURE_WIN - plies + clock,
        })
    }

    /// The tables for the pieces on the board, and whether the colors are
    /// the other way round.
    fn find(&self, board: &Board) -> Option<(&Set, bool)> {
        let count = |color| {
            let count = |i| board.pieces(color, PieceKind::ALL[i]).count() as u8;
            std::array::from_fn(count)
        };
        if board.occupied().count() > self.largest {
            return None;
        }
        let pieces = [count(Color::White), count(Color::Black)];
        let found = (self.index[signature(&pieces)] as usize).checked_sub(1)?;
        Some((&self.sets[found / 2], found % 2 == 1))
    }
}

fn after(board: &Board, mv: Move) -> Board {
    let mut after = board.clone();
    after.make_move(mv);
    after
}

fn is_pawn_move(board: &Board, mv: Move) -> bool {
    board.kind(PieceKind::Pawn).contains(mv.from())
}

fn is_checkmate(board: &Board) -> bool {
    board.in_check() && board.legal_moves().is_empty()
}

fn captures(board: &Board) -> impl Iterator<Item = Move> {
    // The quick way leaves out the ones that promote to something else than
    // a queen, but here every move counts.
    let us = board.side_to_move;
    let last_step = match us {
        Color::White => 6,
        Color::Black => 1,
    };
    let promotes = board
        .pieces(us, PieceKind::Pawn)
        .into_iter()
        .any(|sq| sq.rank() == last_step);
    let moves = if promotes {
        board.legal_moves()
    } else {
        board.legal_captures(&board.king_danger())
    };
    let count = moves.len();
    (0..count)
        .map(move |i| moves[i])
        .filter(|mv| mv.is_capture())
}

/// How many pawns, knights, bishops, rooks and queens a side has.
type Counts = [u8; 5];

/// Reads one half of a file's name, such as "KRP".
fn counts(name: &str) -> Option<Counts> {
    let mut counts = [0; 5];
    for letter in name.strip_prefix('K')?.chars() {
        counts["PNBRQ".find(letter)?] += 1;
    }
    Some(counts)
}

/// A different small number for each set of pieces: every piece adds a digit
/// from 1 to 10 for its color and kind.
fn signature(pieces: &[Counts; 2]) -> usize {
    let mut signature = 0;
    for (kind, &count) in pieces.iter().flatten().enumerate() {
        for _ in 0..count {
            signature = 11 * signature + kind + 1;
        }
    }
    signature
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Outcome,
    Distance,
}

/// One file.
struct Table {
    data: Mapping,
    men: usize,
    /// How many pawns each side has. First the side with the fewest, if it
    /// has any, because that is where the numbering starts.
    pawns: [usize; 2],
    /// Whether both sides have the same pieces.
    symmetric: bool,
    /// The lists of results. With pawns there is one for each file that the
    /// first pawn can be on, a to d. The others are their mirror images. In
    /// outcome tables, the ones with the other side to move come after that.
    parts: Vec<Part>,
}

enum Found {
    /// With the part's flags and map.
    Value(i32, (u8, [usize; 4])),
    /// The file only has the positions with the other side to move.
    OtherSide,
}

// Flags in distance tables.
/// The side to move the table is about.
const SIDE: u8 = 1;
/// The numbers stand for others, listed in the file.
const MAPPED: u8 = 2;
/// Wins and losses are counted in plies, not in moves of two plies.
const WIN_PLIES: u8 = 4;
const LOSS_PLIES: u8 = 8;
/// The listed numbers take two bytes.
const WIDE: u8 = 16;

impl Table {
    /// Reads everything but the results themselves. None if there is no such
    /// file, or it can't be right.
    fn open(path: &Path, kind: Kind, pieces: &[Counts; 2]) -> Option<Table> {
        let data = Mapping::open(path).ok()?;
        let bytes = data.bytes();
        let magic: [u8; 4] = match kind {
            Kind::Outcome => [0x71, 0xe8, 0x23, 0x5d],
            Kind::Distance => [0xd7, 0x66, 0x0c, 0xa5],
        };
        // Whole blocks of 64 bytes and a checksum. Half a download is not.
        if bytes.len() % 64 != 16 || !bytes.starts_with(&magic) {
            return None;
        }

        let men = 2 + pieces.iter().flatten().sum::<u8>() as usize;
        let mut pawns = pieces.map(|counts| counts[0] as usize);
        if pawns[1] > 0 && (pawns[0] == 0 || pawns[0] > pawns[1]) {
            pawns.swap(0, 1);
        }
        let has_pawns = pawns[0] > 0;
        // Is there any piece that a side has just one of?
        let unique = pieces.iter().flatten().any(|&count| count == 1);
        let sides = 1 + (kind == Kind::Outcome && bytes[4] & 1 != 0) as usize;
        let files = if has_pawns { 4 } else { 1 };

        // First how the positions are numbered. The two sides to move share
        // their bytes, half of the bits for each.
        let mut parts: Vec<Option<Part>> = (0..files * sides).map(|_| None).collect();
        let mut at = 5;
        for file in 0..files {
            let length = men + 1 + (pawns[1] > 0) as usize;
            let row = bytes.get(at..at + length)?;
            for side in 0..sides {
                let row: Vec<u8> = row.iter().map(|b| b >> (4 * side) & 15).collect();
                parts[file + side * files] = Some(Part::new(&row, men, pawns, unique, file)?);
            }
            at += length;
        }
        let mut parts: Vec<Part> = parts.into_iter().collect::<Option<_>>()?;
        at += at & 1;

        // From here on it goes file by file, and for each both sides.
        let order: Vec<usize> = (0..files)
            .flat_map(|file| (0..sides).map(move |side| file + side * files))
            .collect();
        let mut sizes = vec![[0; 3]; parts.len()];
        for &i in &order {
            let part = &mut parts[i];
            part.flags = *bytes.get(at)?;
            (part.packed, sizes[i], at) = Packed::read(bytes, at, part.count, kind)?;
        }
        if kind == Kind::Distance {
            for part in &mut parts {
                if part.flags & MAPPED == 0 {
                    continue;
                }
                let wide = part.flags & WIDE != 0;
                at += at & wide as usize;
                for start in &mut part.map {
                    if wide {
                        *start = at + 2;
                        at += 2 + 2 * u16_at(bytes, at)? as usize;
                    } else {
                        *start = at + 1;
                        at += 1 + *bytes.get(at)? as usize;
                    }
                }
            }
            at += at & 1;
        }
        for &i in &order {
            parts[i].packed.index = at;
            at += sizes[i][0];
        }
        for &i in &order {
            parts[i].packed.lengths = at;
            at += sizes[i][1];
        }
        for &i in &order {
            at = at.next_multiple_of(64);
            parts[i].packed.blocks = at;
            at += sizes[i][2];
        }
        (at <= bytes.len()).then_some(())?;
        Some(Table {
            men,
            pawns,
            symmetric: pieces[0] == pieces[1],
            parts,
            data,
        })
    }

    /// The number in the file for this position. `turned` says that black
    /// has the pieces that are white in the file.
    fn look_up(&self, board: &Board, turned: bool) -> Option<Found> {
        let black = board.side_to_move == Color::Black;
        // With the same pieces for both, only white to move is in the file.
        let (turned, side) = if self.symmetric {
            (black, false)
        } else {
            (turned, black != turned)
        };
        let has_pawns = self.pawns[0] > 0;
        // Turned around, black's pawns go up the board.
        let flip = if turned && has_pawns { 56 } else { 0 };
        let mut squares = [0; MAX_MEN];
        let place = |part: &Part, squares: &mut [usize; MAX_MEN], from: usize| {
            let piece = part.pieces[from];
            let color = Color::ALL[(piece > 8) as usize ^ turned as usize];
            let kind = PieceKind::ALL[(piece & 7) as usize - 1];
            let mut n = from;
            for sq in board.pieces(color, kind) {
                *squares.get_mut(n)? = sq.index() ^ flip;
                n += 1;
            }
            (n > from).then_some(n)
        };

        let mut file = 0;
        let mut n = 0;
        if has_pawns {
            // The first pawn is the one closest to the edge of the board.
            n = place(&self.parts[0], &mut squares, 0)?;
            for i in 1..self.pawns[0] {
                if from_edge(squares[i]) < from_edge(squares[0]) {
                    squares.swap(0, i);
                }
            }
            file = from_edge(squares[0]) / 6;
        }
        let files = if has_pawns { 4 } else { 1 };
        let mut part = &self.parts[file];
        if self.parts.len() > files {
            part = &self.parts[file + files * side as usize];
        } else if part.is_distance() && !self.symmetric && (part.flags & SIDE != 0) != side {
            return Some(Found::OtherSide);
        }
        while n < self.men {
            n = place(part, &mut squares, n)?;
        }
        let number = part.number(&mut squares[..self.men], self.pawns);
        let value = part.packed.get(self.data.bytes(), number)?;
        Some(Found::Value(value, (part.flags, part.map)))
    }

    /// What a number in a distance table means.
    fn plies(&self, value: i32, flags: u8, map: [usize; 4], outcome: Outcome) -> Option<i32> {
        let mut value = value;
        if flags & MAPPED != 0 {
            // Wins, losses, late wins and late losses, in this order.
            let start = map[[1, 3, 0, 2, 0][(outcome + 2) as usize]];
            let bytes = self.data.bytes();
            value = if flags & WIDE != 0 {
                u16_at(bytes, start + 2 * value as usize)? as i32
            } else {
                *bytes.get(start + value as usize)? as i32
            };
        }
        let in_plies = match outcome {
            WIN => flags & WIN_PLIES != 0,
            LOSS => flags & LOSS_PLIES != 0,
            _ => false,
        };
        Some(if in_plies { value } else { 2 * value })
    }
}

/// One list of results, and how its positions are numbered.
struct Part {
    /// Which piece comes first, second and so on: 1 to 6 for a white pawn,
    /// knight, bishop, rook, queen or king, and 9 to 14 for the black ones.
    /// Equal pieces are next to each other.
    pieces: [u8; MAX_MEN],
    /// The pieces are numbered in groups. These are their sizes, each at the
    /// index of its first piece.
    groups: [usize; MAX_MEN],
    /// What the number of each group is multiplied by.
    factors: [usize; MAX_MEN],
    /// How many positions there are.
    count: usize,
    flags: u8,
    /// Where in the file the numbers are listed that the ones for wins,
    /// losses, late wins and late losses stand for.
    map: [usize; 4],
    packed: Packed,
}

impl Part {
    /// `row` says in what order the groups are numbered, and then which
    /// pieces there are. `file` is the first pawn's, 0 to 3.
    fn new(row: &[u8], men: usize, pawns: [usize; 2], unique: bool, file: usize) -> Option<Part> {
        let has_more_pawns = pawns[1] > 0;
        let order = row[0] as usize;
        let order_pawns = if has_more_pawns { row[1] as usize } else { 15 };
        let mut pieces = [0; MAX_MEN];
        pieces[..men].copy_from_slice(&row[1 + has_more_pawns as usize..]);
        if pieces[..men].iter().any(|p| !matches!(p, 1..=6 | 9..=14)) {
            return None;
        }

        // The first group is special. With pawns it's all the pawns of one
        // color, and then those of the other. Otherwise it's three pieces
        // that differ, or the two kings if there aren't three.
        let mut groups = [0; MAX_MEN];
        groups[0] = match (pawns[0], unique) {
            (0, true) => 3,
            (0, false) => 2,
            (pawns, _) => pawns,
        };
        let mut next = groups[0];
        if has_more_pawns {
            groups[next] = pawns[1];
            next += pawns[1];
        }
        let first_normal = next;
        while next < men {
            let equal = |&&p: &&u8| p == pieces[next];
            groups[next] = pieces[next..men].iter().take_while(equal).count();
            next += groups[next];
        }

        let mut factors = [0; MAX_MEN];
        let mut count = 1;
        let mut next = first_normal;
        let mut free = 64 - next;
        let mut turn = 0;
        while next < men || turn == order || turn == order_pawns {
            if turn == order {
                factors[0] = count;
                count *= match (pawns[0], unique) {
                    (0, true) => 31_332,
                    (0, false) => 462,
                    (pawns, _) => NUMBERS.first_pawns[pawns - 1][file],
                };
            } else if turn == order_pawns {
                factors[groups[0]] = count;
                count *= choose(48 - groups[0], pawns[1]);
            } else {
                factors[next] = count;
                count *= choose(free, groups[next]);
                free -= groups[next];
                next += groups[next];
            }
            turn += 1;
        }
        Some(Part {
            pieces,
            groups,
            factors,
            count,
            flags: 0,
            map: [0; 4],
            packed: Packed::default(),
        })
    }

    /// Whether it has a map or flags. Outcome tables have neither.
    fn is_distance(&self) -> bool {
        self.packed.kind == Kind::Distance
    }

    /// The number of the position with the pieces on these squares.
    fn number(&self, squares: &mut [usize], pawns: [usize; 2]) -> usize {
        let transform = |squares: &mut [usize], f: fn(usize) -> usize| {
            squares.iter_mut().for_each(|sq| *sq = f(*sq));
        };
        // The first piece always goes on the left half.
        if squares[0] % 8 > 3 {
            transform(squares, |sq| sq ^ 7);
        }
        let first = self.groups[0];
        let mut done = first;
        let mut number;
        if pawns[0] > 0 {
            squares[1..first].sort_by_key(|&sq| std::cmp::Reverse(pawn_order(sq)));
            number = NUMBERS.pawns[first - 1][from_edge(squares[0])];
            for (i, &sq) in squares[1..first].iter().enumerate() {
                number += choose(pawn_order(sq), first - 1 - i);
            }
            number *= self.factors[0];
            if pawns[1] > 0 {
                number += number_group(squares, done, pawns[1], 8) * self.factors[done];
                done += pawns[1];
            }
        } else {
            // Without pawns, it also goes on the bottom half, and below the
            // diagonal from a1 to h8. If it's on that diagonal, the next
            // one that isn't goes below it.
            if squares[0] / 8 > 3 {
                transform(squares, |sq| sq ^ 56);
            }
            let off = squares.iter().position(|&sq| sq / 8 != sq % 8);
            if off.is_some_and(|i| i < first && squares[i] / 8 > squares[i] % 8) {
                transform(squares, |sq| sq / 8 + sq % 8 * 8);
            }
            number = self.factors[0]
                * if first == 3 {
                    number_three(squares)
                } else {
                    let first = NUMBERS.triangle[squares[0]] as usize;
                    NUMBERS.kings[first][squares[1]] as usize
                };
        }
        while done < squares.len() {
            number += number_group(squares, done, self.groups[done], 0) * self.factors[done];
            done += self.groups[done];
        }
        number
    }
}

/// Numbers the `count` equal pieces from `start` on. The squares that are
/// taken already, by the pieces before them, are left out. So are the first
/// `lowest`.
fn number_group(squares: &mut [usize], start: usize, count: usize, lowest: usize) -> usize {
    let (before, group) = squares.split_at_mut(start);
    let group = &mut group[..count];
    group.sort_unstable();
    let number = |(i, &sq): (usize, &usize)| {
        let taken = before.iter().filter(|&&other| other < sq).count();
        choose(sq.saturating_sub(taken + lowest), i + 1)
    };
    group.iter().enumerate().map(number).sum()
}

/// Numbers three pieces that differ, by how many of them are on the
/// diagonal from a1 to h8.
fn number_three(squares: &[usize]) -> usize {
    let [a, b, c] = [squares[0], squares[1], squares[2]];
    let on_diagonal = |sq: usize| sq / 8 == sq % 8;
    let skip_b = (b > a) as usize;
    let skip_c = (c > a) as usize + (c > b) as usize;
    if !on_diagonal(a) {
        NUMBERS.triangle[a] as usize * 63 * 62 + (b - skip_b) * 62 + c - skip_c
    } else if !on_diagonal(b) {
        6 * 63 * 62 + a / 8 * 28 * 62 + below_diagonal(b) * 62 + c - skip_c
    } else if !on_diagonal(c) {
        6 * 63 * 62 + 4 * 28 * 62 + a / 8 * 7 * 28 + (b / 8 - skip_b) * 28 + below_diagonal(c)
    } else {
        6 * 63 * 62
            + 4 * 28 * 62
            + 4 * 7 * 28
            + a / 8 * 7 * 6
            + (b / 8 - skip_b) * 6
            + (c / 8 - skip_c)
    }
}

/// Numbers the 28 squares below the diagonal: b1 to h1, c2 to h2, and so on.
/// The ones above it never come up.
fn below_diagonal(sq: usize) -> usize {
    let (file, rank) = (sq % 8, sq / 8);
    let (file, rank) = (file.max(rank), file.min(rank));
    rank * 7 - rank * rank.saturating_sub(1) / 2 + file - rank - 1
}

/// Numbers the 24 squares where the first pawn can be, up the a-file first.
/// The right half counts as its mirror image.
const fn from_edge(sq: usize) -> usize {
    let file = sq % 8;
    let edge = if file > 3 { 7 - file } else { file };
    6 * edge + sq / 8 - 1
}

/// The other pawns are sorted by this. It starts in the middle of the
/// seventh rank, and the a- and h-files come last.
const fn pawn_order(sq: usize) -> usize {
    47 - 2 * from_edge(sq) - (sq % 8 > 3) as usize
}

/// In how many ways `k` squares can be chosen from `n`.
const fn choose(n: usize, k: usize) -> usize {
    NUMBERS.choose[k][n] as usize
}

/// Things about the numbering that are worked out once, by the compiler.
struct Numbers {
    choose: [[u32; 65]; MAX_MEN],
    /// The ten squares of the triangle a1-d1-d4. The diagonal comes last.
    triangle: [u8; 64],
    /// The 462 ways to place two kings, by the first one's number in the
    /// triangle and the other one's square.
    kings: [[u16; 64]; 10],
    /// The number of the first position with the first pawn here, by how
    /// many other pawns there are. It starts at zero on every file.
    pawns: [[usize; 24]; MAX_MEN],
    /// How many ways there are to place these pawns, by the file that the
    /// first one is on.
    first_pawns: [[usize; 4]; MAX_MEN],
}

static NUMBERS: Numbers = Numbers::NEW;

impl Numbers {
    const NEW: Numbers = {
        let mut choose = [[0; 65]; MAX_MEN];
        let mut n = 0;
        while n < 65 {
            choose[0][n] = 1;
            let mut k = 1;
            while k < MAX_MEN && n > 0 {
                choose[k][n] = choose[k][n - 1] + choose[k - 1][n - 1];
                k += 1;
            }
            n += 1;
        }

        let mut triangle = [0; 64];
        let squares = [1, 2, 3, 10, 11, 19, 0, 9, 18, 27];
        let mut i = 0;
        while i < 10 {
            triangle[squares[i]] = i as u8;
            i += 1;
        }

        // The kings can't be next to each other. If the first is on the
        // diagonal, the second isn't above it. Both on the diagonal come
        // after all the others.
        let mut kings = [[0; 64]; 10];
        let mut next = 0;
        let mut both = 0;
        while both < 2 {
            let mut i = 0;
            while i < 10 {
                let a = squares[i];
                let mut b = 0;
                while b < 64 {
                    let apart = (a % 8).abs_diff(b % 8) > 1 || (a / 8).abs_diff(b / 8) > 1;
                    let on_diagonal = i >= 6 && b / 8 == b % 8;
                    let above = i >= 6 && b / 8 > b % 8;
                    if apart && !above && on_diagonal == (both == 1) {
                        kings[i][b] = next;
                        next += 1;
                    }
                    b += 1;
                }
                i += 1;
            }
            both += 1;
        }

        let mut pawns = [[0; 24]; MAX_MEN];
        let mut first_pawns = [[0; 4]; MAX_MEN];
        let mut others = 0;
        while others < MAX_MEN {
            let mut i = 0;
            while i < 24 {
                let (file, rank) = (i / 6, i % 6 + 1);
                pawns[others][i] = first_pawns[others][file];
                first_pawns[others][file] += choose[others][pawn_order(8 * rank + file)] as usize;
                i += 1;
            }
            others += 1;
        }
        Numbers {
            choose,
            triangle,
            kings,
            pawns,
            first_pawns,
        }
    };
}

/// A compressed list of numbers.
///
/// Two numbers that often come one after the other get a symbol of their
/// own, and so do two symbols, until there are up to 4,095 symbols that can
/// each stand for up to 256 numbers. The symbols are then written with few
/// bits for the common ones and more for the rest (a "Huffman code").
struct Packed {
    kind: Kind,
    /// If every number is the same, this is it, and there is nothing else.
    constant: Option<i32>,
    /// The size of a block, as a power of two.
    block_bits: u8,
    /// There is an entry in the index for every so many numbers, as a power
    /// of two.
    index_bits: u8,
    /// The number of bits of the shortest symbols.
    shortest: usize,
    /// For each length from there on, the lowest code, at the top of 64 bits.
    /// Longer codes are always lower.
    lowest: Vec<u64>,
    /// The first symbol of each length.
    first: Vec<u16>,
    symbols: Vec<Symbol>,
    // Where the rest is in the file.
    index: usize,
    lengths: usize,
    blocks: usize,
}

#[derive(Clone, Copy)]
struct Symbol {
    /// The two symbols it stands for, or the number and `NUMBER`.
    parts: [u16; 2],
    /// How many numbers it stands for, minus one.
    more: u8,
}

const NUMBER: u16 = 0xfff;

impl Default for Packed {
    fn default() -> Packed {
        Packed {
            kind: Kind::Outcome,
            constant: Some(0),
            block_bits: 0,
            index_bits: 0,
            shortest: 0,
            lowest: Vec::new(),
            first: Vec::new(),
            symbols: Vec::new(),
            index: 0,
            lengths: 0,
            blocks: 0,
        }
    }
}

impl Packed {
    /// Reads the part at `at` for a list of `count` numbers. Returns it with
    /// the sizes of its index, lengths and blocks, which are further on in
    /// the file, and where it ends.
    fn read(
        bytes: &[u8],
        at: usize,
        count: usize,
        kind: Kind,
    ) -> Option<(Packed, [usize; 3], usize)> {
        let head = bytes.get(at..)?;
        if head.first()? & 0x80 != 0 {
            let packed = Packed {
                kind,
                constant: Some(match kind {
                    Kind::Outcome => *head.get(1)? as i32,
                    Kind::Distance => 0,
                }),
                ..Packed::default()
            };
            return Some((packed, [0; 3], at + 2));
        }
        let head = |i: usize| head.get(i).copied();
        let (block_bits, index_bits) = (head(1)?, head(2)?);
        let blocks = u32::from_le_bytes([head(4)?, head(5)?, head(6)?, head(7)?]) as usize;
        // Some lengths of blocks that don't exist, so that a search for the
        // right block never runs out of the list.
        let lengths = blocks + head(3)? as usize;
        let (longest, shortest) = (head(8)? as usize, head(9)? as usize);
        if !(1..=32).contains(&shortest)
            || !(shortest..=32).contains(&longest)
            || index_bits > 40
            || block_bits > 32
        {
            return None;
        }
        let n = longest - shortest + 1;
        let at = at + 10;
        let first: Vec<u16> = (0..n)
            .map(|i| u16_at(bytes, at + 2 * i))
            .collect::<Option<_>>()?;
        let mut lowest = vec![0u64; n];
        for i in (0..n - 1).rev() {
            let codes = lowest[i + 1] + first[i] as u64;
            lowest[i] = codes.checked_sub(first[i + 1] as u64)? / 2;
        }
        for (i, code) in lowest.iter_mut().enumerate() {
            *code <<= 64 - (shortest + i);
        }

        let at = at + 2 * n;
        let count_symbols = u16_at(bytes, at)? as usize;
        let at = at + 2;
        let packed_symbols = bytes.get(at..at + 3 * count_symbols)?;
        let mut symbols: Vec<Symbol> = packed_symbols
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[a, b, c]| Symbol {
                // 12 bits each.
                parts: [
                    (b as u16 & 15) << 8 | a as u16,
                    (c as u16) << 4 | b as u16 >> 4,
                ],
                more: 0,
            })
            .collect();
        let mut known = vec![false; count_symbols];
        for i in 0..count_symbols {
            count_numbers(&mut symbols, &mut known, i, 0)?;
        }
        let at = at + 3 * count_symbols;
        let sizes = [
            6 * count.div_ceil(1 << index_bits),
            2 * lengths,
            blocks << block_bits,
        ];
        let packed = Packed {
            kind,
            constant: None,
            block_bits,
            index_bits,
            shortest,
            lowest,
            first,
            symbols,
            ..Packed::default()
        };
        Some((packed, sizes, at + (at & 1)))
    }

    /// The number at this place in the list. None if the file is broken.
    fn get(&self, bytes: &[u8], number: usize) -> Option<i32> {
        if let Some(constant) = self.constant {
            return Some(constant);
        }
        // An entry of the index has the block and the place in it of the
        // number in the middle of the stretch it is about. From there it's a
        // few blocks at most.
        let entry = self.index + 6 * (number >> self.index_bits);
        let entry = bytes.get(entry..entry + 6)?;
        let mut block = u32::from_le_bytes(entry[..4].try_into().unwrap()) as usize;
        let mut skip = u16::from_le_bytes([entry[4], entry[5]]) as i64;
        skip += (number & ((1 << self.index_bits) - 1)) as i64;
        skip -= 1 << self.index_bits >> 1;
        // How many numbers there are in a block, minus one.
        let length = |block: usize| u16_at(bytes, self.lengths + 2 * block).map(i64::from);
        while skip < 0 {
            block = block.checked_sub(1)?;
            skip += length(block)? + 1;
        }
        while skip > length(block)? {
            skip -= length(block)? + 1;
            block += 1;
        }

        // Read symbols until the one with our number in it.
        let mut at = self.blocks + (block << self.block_bits);
        let mut bits = u64::from_be_bytes(*bytes.get(at..)?.first_chunk()?);
        at += 8;
        let mut used = 0;
        let mut symbol;
        loop {
            let length = self.lowest.iter().position(|&lowest| bits >= lowest)?;
            let size = self.shortest + length;
            let code = (bits - self.lowest[length]) >> (64 - size);
            symbol = *self
                .symbols
                .get(self.first[length] as usize + code as usize)?;
            if skip <= symbol.more as i64 {
                break;
            }
            skip -= symbol.more as i64 + 1;
            bits <<= size;
            used += size;
            if used >= 32 {
                used -= 32;
                // The last symbols may be right at the end of the file.
                let next = bytes.get(at..).and_then(|b| b.first_chunk());
                bits |= (u32::from_be_bytes(*next.unwrap_or(&[0; 4])) as u64) << used;
                at += 4;
            }
        }
        // And take that one apart.
        while symbol.more > 0 {
            let left = self.symbols[symbol.parts[0] as usize];
            if skip <= left.more as i64 {
                symbol = left;
            } else {
                skip -= left.more as i64 + 1;
                symbol = self.symbols[symbol.parts[1] as usize];
            }
        }
        Some(symbol.parts[0] as i32)
    }
}

/// Finds out how many numbers symbol `i` stands for. None if it is part of
/// itself, or has a part that doesn't exist.
fn count_numbers(symbols: &mut [Symbol], known: &mut [bool], i: usize, deep: usize) -> Option<u8> {
    let symbol = *symbols.get(i)?;
    if !known[i] {
        if symbol.parts[1] != NUMBER {
            (deep < 256).then_some(())?;
            let [a, b] = symbol.parts.map(|part| part as usize);
            let a = count_numbers(symbols, known, a, deep + 1)?;
            let b = count_numbers(symbols, known, b, deep + 1)?;
            symbols[i].more = a.checked_add(b)?.checked_add(1)?;
        }
        known[i] = true;
    }
    Some(symbols[i].more)
}

fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(*bytes.get(at..)?.first_chunk()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Piece, Square};

    /// The five sets with three pieces are small enough to come along.
    fn tables() -> Tables {
        let tables = Tables::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tables"));
        assert_eq!((tables.count(), tables.largest()), (5, 3));
        tables
    }

    fn board(fen: &str) -> Board {
        Board::from_fen(fen).unwrap()
    }

    /// Every legal position with two kings and one more piece.
    fn three_pieces() -> impl Iterator<Item = Board> {
        let all = 5 * 2 * 2 * 64 * 64 * 64;
        (0..all).filter_map(|mut n: usize| {
            let mut next = |size| {
                let digit = n % size;
                n /= size;
                digit
            };
            let squares = [64; 3].map(|size| Square::new(next(size) as u8));
            let kind = PieceKind::ALL[next(5)];
            let color = Color::ALL[next(2)];
            let [white, black, piece] = squares;
            if white == black || white == piece || black == piece {
                return None;
            }
            if kind == PieceKind::Pawn && matches!(piece.rank(), 0 | 7) {
                return None;
            }
            let mut board = Board::empty();
            board.put(white, Piece::new(Color::White, PieceKind::King));
            board.put(black, Piece::new(Color::Black, PieceKind::King));
            board.put(piece, Piece::new(color, kind));
            board.side_to_move = Color::ALL[next(2)];
            let them = board.side_to_move.flip();
            let hanging = board.is_attacked(board.king_square(them), them.flip());
            (!hanging).then_some(board)
        })
    }

    /// The result of a position has to be that of its best move, and the
    /// distance one more than after the fastest one. That can only be true
    /// everywhere if every position is looked up in the right place.
    #[test]
    fn agrees_with_itself() {
        let tables = tables();
        // All of them would take minutes in a normal test run.
        for board in three_pieces().step_by(499) {
            let outcome = tables.outcome(&board).unwrap();
            let moves = board.legal_moves();
            let best = moves
                .iter()
                .map(|&mv| -tables.outcome(&after(&board, mv)).unwrap())
                .max();
            let expected = best.unwrap_or(if board.in_check() { LOSS } else { DRAW });
            assert_eq!(outcome, expected, "{}", board.to_fen());

            let distance = tables.distance(&board).unwrap();
            assert_eq!(distance.signum(), outcome.signum(), "{}", board.to_fen());
            if outcome == WIN && distance > 2 {
                let after = moves.iter().map(|&mv| after(&board, mv));
                let quiet = after.filter(|next| next.halfmove_clock > 0);
                let fastest = quiet
                    .map(|next| -tables.distance(&next).unwrap())
                    .filter(|&plies| plies > 0)
                    .min();
                // Some tables count in moves instead of plies.
                let difference = distance - fastest.unwrap();
                assert!((0..=2).contains(&difference), "{}", board.to_fen());
            }
        }
    }

    #[test]
    fn known_endings() {
        let tables = tables();
        for (fen, outcome) in [
            // King in front of its pawn, and whoever has to move loses out.
            ("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1", WIN),
            ("4k3/8/4K3/4P3/8/8/8/8 b - - 0 1", LOSS),
            ("8/8/8/4k3/8/4K3/4P3/8 w - - 0 1", DRAW),
            // A pawn on the edge is not enough.
            ("k7/8/K7/P7/8/8/8/8 w - - 0 1", DRAW),
            // The same for black.
            ("8/8/8/8/4p3/4k3/8/4K3 w - - 0 1", LOSS),
            // Stalemate, and a queen that can be taken.
            ("k7/2Q5/1K6/8/8/8/8/8 b - - 0 1", DRAW),
            ("8/8/8/8/8/8/1Q6/k1K5 b - - 0 1", LOSS),
            ("8/8/8/8/8/2K5/8/kQ6 b - - 0 1", DRAW),
            // One bishop can't win.
            ("8/8/8/4k3/8/4K3/4B3/8 w - - 0 1", DRAW),
        ] {
            assert_eq!(tables.outcome(&board(fen)), Some(outcome), "{fen}");
        }
    }

    #[test]
    fn covers_only_what_it_has() {
        let tables = tables();
        let four = board("4k3/8/4K3/4P3/8/8/8/7R w - - 0 1");
        assert!(!tables.cover(&four));
        assert_eq!(tables.outcome(&four), None);
        assert_eq!(tables.best_moves(&four, false), None);
        let castling = board("4k3/8/8/8/8/8/8/4K2R w K - 0 1");
        assert!(!tables.cover(&castling));
        assert_eq!(Tables::open("/no/such/folder").count(), 0);
    }

    #[test]
    fn only_the_right_moves() {
        let tables = tables();
        let best = |fen, repeats| -> Vec<String> {
            let moves = tables.best_moves(&board(fen), repeats).unwrap();
            moves.iter().map(|mv| mv.to_string()).collect()
        };
        // Only stepping aside to the right side keeps the opposition.
        let fen = "3k4/8/3K4/3P4/8/8/8/8 w - - 0 1";
        assert!(!best(fen, false).is_empty());
        // Mate in one: any winning move will do, until positions repeat.
        let fen = "k7/8/1K6/8/8/8/8/7R w - - 0 1";
        assert!(best(fen, false).len() > 1);
        assert_eq!(best(fen, true), ["h1h8"]);
        assert_eq!(best(&fen.replace(" 0 1", " 99 1"), false), ["h1h8"]);
    }

    /// Whatever is in the files, the engine must not crash.
    #[test]
    fn broken_files() {
        let folder = std::env::temp_dir().join(format!("mayfly-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let good = ["rtbw", "rtbz"].map(|ending| {
            let source = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tables/KPvK");
            let bytes = fs::read(format!("{source}.{ending}")).unwrap();
            let path = folder.join("KPvK").with_extension(ending);
            fs::write(&path, &bytes).unwrap();
            (path, bytes)
        });
        let positions: Vec<Board> = three_pieces()
            .filter(|b| b.kind(PieceKind::Pawn).count() == 1)
            .step_by(1_009)
            .collect();
        for i in 0..400 {
            let (path, bytes) = &good[i % 2];
            let mut broken = bytes.clone();
            // Mostly in the first part, where everything is described.
            let at = i * 7_919 % if i % 8 < 2 { bytes.len() } else { 700 };
            broken[at] ^= 1 << (i % 7);
            fs::write(path, &broken).unwrap();
            let tables = Tables::open(folder.to_str().unwrap());
            for board in &positions {
                tables.outcome(board);
                tables.best_moves(board, false);
            }
            drop(tables);
            fs::write(path, bytes).unwrap();
        }
        // Half a download.
        let (path, bytes) = &good[0];
        fs::write(path, &bytes[..bytes.len() / 2]).unwrap();
        assert_eq!(Tables::open(folder.to_str().unwrap()).count(), 0);
        fs::remove_dir_all(&folder).unwrap();
    }
}
