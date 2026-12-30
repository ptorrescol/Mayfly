//! Legal move generation and making moves.
//!
//! A move is illegal if it leaves our own king in check. The simple way to
//! find out is to play it and look, but that takes a lot of time. So the
//! generator looks at the king first, and works out what it has to know
//! about the position only once:
//!
//! - **Which pieces give check.** Against one of them, the other pieces can
//!   only take it or step in between. Against two only the king can move.
//! - **Which of our pieces are pinned**, because they shield the king.
//!   They can only move along the line of the pin.
//!
//! With that, only legal moves are generated. The king itself just looks
//! whether the square it goes to is attacked. En passant is the one move
//! that is still played on a copy of the board, since it takes two pawns
//! off a line at once. It is too rare to matter.
//!
//! Perft proves it right.

use crate::attacks::{
    between, bishop_attacks, king_attacks, knight_attacks, line_through, pawn_attacks,
    queen_attacks, rook_attacks,
};
use crate::bitboard::Bitboard;
use crate::board::{Board, CastlingRights};
#[cfg(target_arch = "x86_64")]
use crate::lists;
use crate::moves::{Move, MoveList};
#[cfg(target_arch = "x86_64")]
use crate::processor::{Level, level};
use crate::types::{Color, Piece, PieceKind, Square};

/// The queen comes first, so that the captures can do with one.
const PROMOTION_PIECES: [PieceKind; 4] = [
    PieceKind::Queen,
    PieceKind::Rook,
    PieceKind::Bishop,
    PieceKind::Knight,
];

/// For each square, the castling rights that survive a move from or to
/// it. Moving the king loses both of its rights; moving a rook, or
/// capturing it on its home square, loses that side's right.
const CASTLING_KEEP: [u8; 64] = {
    let mut keep = [15u8; 64];
    keep[0] = 15 & !CastlingRights::WHITE_QUEENSIDE; // a1
    keep[4] = 15 & !(CastlingRights::WHITE_KINGSIDE | CastlingRights::WHITE_QUEENSIDE); // e1
    keep[7] = 15 & !CastlingRights::WHITE_KINGSIDE; // h1
    keep[56] = 15 & !CastlingRights::BLACK_QUEENSIDE; // a8
    keep[60] = 15 & !(CastlingRights::BLACK_KINGSIDE | CastlingRights::BLACK_QUEENSIDE); // e8
    keep[63] = 15 & !CastlingRights::BLACK_KINGSIDE; // h8
    keep
};

/// For each kind of piece, some squares.
pub type ByKind = [Bitboard; 6];

/// The squares one side attacks.
#[derive(Clone, Copy)]
pub struct Threats {
    /// All of them.
    pub attacked: Bitboard,
    /// For each kind of piece, the squares attacked by something cheaper.
    pub by_cheaper: ByKind,
}

impl Board {
    /// Is `sq` attacked by any piece of color `by`?
    ///
    /// Trick: put each kind of piece on `sq` and see if it hits an enemy
    /// piece of the same kind. A knight on `sq` attacks exactly the
    /// squares that knights can attack `sq` from, and so on.
    pub fn is_attacked(&self, sq: Square, by: Color) -> bool {
        self.is_attacked_through(sq, by, self.occupied())
    }

    /// The same, but only the pieces in `occupied` stand in the way.
    fn is_attacked_through(&self, sq: Square, by: Color, occupied: Bitboard) -> bool {
        let queens = self.pieces(by, PieceKind::Queen);

        // A pawn of `by` attacks `sq` if a pawn of the other color on
        // `sq` would attack the pawn's square.
        !(pawn_attacks(by.flip(), sq) & self.pieces(by, PieceKind::Pawn)).is_empty()
            || !(knight_attacks(sq) & self.pieces(by, PieceKind::Knight)).is_empty()
            || !(king_attacks(sq) & self.pieces(by, PieceKind::King)).is_empty()
            || !(bishop_attacks(sq, occupied) & (self.pieces(by, PieceKind::Bishop) | queens))
                .is_empty()
            || !(rook_attacks(sq, occupied) & (self.pieces(by, PieceKind::Rook) | queens))
                .is_empty()
    }

    pub fn in_check(&self) -> bool {
        let us = self.side_to_move;
        self.is_attacked(self.king_square(us), us.flip())
    }

    /// Plays a move. The move must come from the move generator for this
    /// position; anything else may leave the board in a broken state.
    pub fn make_move(&mut self, mv: Move) {
        let us = self.side_to_move;
        let (from, to) = (mv.from(), mv.to());
        let piece = self
            .remove(from)
            .expect("no piece on the move's from square");

        self.halfmove_clock += 1;
        self.en_passant = None;

        if mv.is_en_passant() {
            // The captured pawn is beside us, not on the target square.
            let captured = match us {
                Color::White => Square::new(to.index() as u8 - 8),
                Color::Black => Square::new(to.index() as u8 + 8),
            };
            self.remove(captured);
        } else if self.remove(to).is_some() {
            self.halfmove_clock = 0;
        }

        let kind = mv.promoted_to().unwrap_or(piece.kind);
        self.put(to, Piece::new(us, kind));

        if piece.kind == PieceKind::Pawn {
            self.halfmove_clock = 0;
            if mv.is_double_push() {
                // The skipped square sits halfway between from and to.
                let skipped = (from.index() + to.index()) / 2;
                self.en_passant = Some(Square::new(skipped as u8));
            }
        }

        if mv.is_castle() {
            let rank = from.rank();
            let (rook_from, rook_to) = if mv.flag() == Move::KING_CASTLE {
                (Square::from_coords(7, rank), Square::from_coords(5, rank))
            } else {
                (Square::from_coords(0, rank), Square::from_coords(3, rank))
            };
            let rook = self.remove(rook_from).expect("castling without a rook");
            self.put(rook_to, rook);
        }

        self.castling.0 &= CASTLING_KEEP[from.index()] & CASTLING_KEEP[to.index()];

        if us == Color::Black {
            self.fullmove_number += 1;
        }
        self.side_to_move = us.flip();
    }

    /// Hands the turn to the other side without moving. Not legal in
    /// chess, but useful in the search. Don't call it when in check.
    pub fn pass(&mut self) {
        self.en_passant = None;
        // A position from before the pass coming back is no repetition,
        // as it took an illegal move to get there. With the clock at zero
        // the search won't look that far back.
        self.halfmove_clock = 0;
        if self.side_to_move == Color::Black {
            self.fullmove_number += 1;
        }
        self.side_to_move = self.side_to_move.flip();
    }

    /// All legal moves in this position.
    pub fn legal_moves(&self) -> MoveList {
        self.legal_moves_in(&self.king_danger())
    }

    /// The same, for when `danger` is known already.
    pub fn legal_moves_in(&self, danger: &KingDanger) -> MoveList {
        self.generate::<false>(danger)
    }

    /// Legal captures and queen promotions: the moves that change the
    /// material balance, which is what quiescence search looks at.
    /// Underpromotions are left out; they almost never beat a queen.
    pub fn legal_captures(&self, danger: &KingDanger) -> MoveList {
        self.generate::<true>(danger)
    }

    /// Whether there is any legal move, so whether it isn't mate or
    /// stalemate. Nearly always one piece is enough to know.
    pub fn has_legal_move(&self, danger: &KingDanger) -> bool {
        let us = self.side_to_move;
        if !danger.in_check {
            let free = self.color(us) & !danger.pins.pieces;
            let pawns = free & self.kind(PieceKind::Pawn);
            let ahead = match us {
                Color::White => pawns << 8,
                Color::Black => pawns >> 8,
            };
            if !(ahead & !self.occupied()).is_empty() {
                return true;
            }
            let mut knights = free & self.kind(PieceKind::Knight);
            if knights.any(|from| !(knight_attacks(from) & !self.color(us)).is_empty()) {
                return true;
            }
        }
        !self.legal_moves_in(danger).is_empty()
    }

    /// The legal moves, or with `CAPTURES` only the ones described at
    /// `legal_captures`.
    fn generate<const CAPTURES: bool>(&self, danger: &KingDanger) -> MoveList {
        #[cfg(target_arch = "x86_64")]
        if level() == Level::Avx512 {
            // Safe because the processor was asked whether it can do this.
            return unsafe { self.generate_fast::<CAPTURES>(danger) };
        }
        let enemy = self.color(self.side_to_move.flip());
        self.generate_with::<CAPTURES>(danger, |moves, from, to| {
            for to in to {
                let flag = if enemy.contains(to) {
                    Move::CAPTURE
                } else {
                    Move::QUIET
                };
                moves.push(Move::new(from, to, flag));
            }
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi1,bmi2,popcnt")]
    fn generate_fast<const CAPTURES: bool>(&self, danger: &KingDanger) -> MoveList {
        let enemy = self.color(self.side_to_move.flip());
        self.generate_with::<CAPTURES>(danger, |moves, from, to| {
            lists::push_moves(moves, from, to, enemy)
        })
    }

    /// `push` adds the moves of one piece to all the squares it can reach.
    #[inline(always)]
    fn generate_with<const CAPTURES: bool>(
        &self,
        danger: &KingDanger,
        push: impl Fn(&mut MoveList, Square, Bitboard),
    ) -> MoveList {
        let mut moves = MoveList::new();
        let us = self.side_to_move;
        let own = self.color(us);
        let enemy = self.color(us.flip());
        let occupied = self.occupied();
        let wanted = if CAPTURES { enemy } else { !own };
        let targets = wanted & danger.answers;

        self.pawn_moves::<CAPTURES>(&mut moves, danger);

        let mut add = |from: Square, to: Bitboard| push(&mut moves, from, to);

        // A pinned knight can never stay on the line.
        for from in self.pieces(us, PieceKind::Knight) & !danger.pins.pieces {
            add(from, knight_attacks(from) & targets);
        }
        for from in self.pieces(us, PieceKind::Bishop) {
            let to = bishop_attacks(from, occupied) & targets;
            add(from, to & danger.pins.line_of(from));
        }
        for from in self.pieces(us, PieceKind::Rook) {
            let to = rook_attacks(from, occupied) & targets;
            add(from, to & danger.pins.line_of(from));
        }
        for from in self.pieces(us, PieceKind::Queen) {
            let to = queen_attacks(from, occupied) & targets;
            add(from, to & danger.pins.line_of(from));
        }
        add(danger.king, self.king_steps(danger.king, wanted));

        if !CAPTURES && !danger.in_check {
            self.castling_moves(&mut moves);
        }
        moves
    }

    /// All squares that `by` attacks, its own pieces included.
    pub fn attacked_by(&self, by: Color) -> Bitboard {
        self.threats_by(by).attacked
    }

    /// The same, and which pieces would be lost there because something
    /// cheaper attacks the square.
    pub fn threats_by(&self, by: Color) -> Threats {
        let occupied = self.occupied();
        let pawns = self.pieces(by, PieceKind::Pawn);
        let (left, right) = match by {
            Color::White => (
                (pawns & !Bitboard::FILE_A) << 7,
                (pawns & !Bitboard::FILE_H) << 9,
            ),
            Color::Black => (
                (pawns & !Bitboard::FILE_A) >> 9,
                (pawns & !Bitboard::FILE_H) >> 7,
            ),
        };
        // From cheap to expensive, each with all the cheaper ones.
        let by_pawns = left | right;
        let mut by_minors = by_pawns;
        for from in self.pieces(by, PieceKind::Knight) {
            by_minors |= knight_attacks(from);
        }
        for from in self.pieces(by, PieceKind::Bishop) {
            by_minors |= bishop_attacks(from, occupied);
        }
        let mut by_rooks = by_minors;
        for from in self.pieces(by, PieceKind::Rook) {
            by_rooks |= rook_attacks(from, occupied);
        }
        let mut attacked = by_rooks | king_attacks(self.king_square(by));
        for from in self.pieces(by, PieceKind::Queen) {
            attacked |= queen_attacks(from, occupied);
        }
        let none = Bitboard::EMPTY;
        Threats {
            attacked,
            by_cheaper: [none, by_pawns, by_pawns, by_minors, by_rooks, none],
        }
    }

    /// For each kind of piece, the squares from where it would attack something
    /// worth more, unless something cheaper attacks it there. `threats` holds
    /// what the opponent attacks.
    pub fn attacking_squares(&self, threats: &Threats) -> ByKind {
        use PieceKind::*;
        let them = self.side_to_move.flip();
        let occupied = self.occupied();
        let mut squares = [Bitboard::EMPTY; 6];
        // Seen from the target: a knight on it attacks exactly the squares
        // that a knight can attack it from.
        for from in self.pieces(them, Queen) {
            squares[Rook.index()] |= rook_attacks(from, occupied);
        }
        for from in self.pieces(them, Queen) | self.pieces(them, Rook) {
            squares[Knight.index()] |= knight_attacks(from);
            squares[Bishop.index()] |= bishop_attacks(from, occupied);
        }
        let pieces = self.color(them) & !self.pieces(them, Pawn) & !self.pieces(them, King);
        squares[Pawn.index()] = match them {
            Color::White => (pieces & !Bitboard::FILE_A) << 7 | (pieces & !Bitboard::FILE_H) << 9,
            Color::Black => (pieces & !Bitboard::FILE_A) >> 9 | (pieces & !Bitboard::FILE_H) >> 7,
        };
        for (squares, cheaper) in squares.iter_mut().zip(threats.by_cheaper) {
            *squares &= !cheaper;
        }
        squares
    }

    /// The pieces of the side to move that something cheaper attacks.
    /// `threats` holds what the opponent attacks.
    pub fn hanging(&self, threats: &Threats) -> Bitboard {
        use PieceKind::*;
        let side = self.side_to_move;
        [Knight, Bishop, Rook, Queen]
            .into_iter()
            .fold(Bitboard::EMPTY, |found, kind| {
                found | (self.pieces(side, kind) & threats.by_cheaper[kind.index()])
            })
    }

    /// The squares among `targets` that our king can step to.
    fn king_steps(&self, king: Square, targets: Bitboard) -> Bitboard {
        let them = self.side_to_move.flip();
        // The king doesn't shield the squares behind it: it leaves.
        let mut occupied = self.occupied();
        occupied.clear(king);
        let mut steps = Bitboard::EMPTY;
        for to in king_attacks(king) & targets {
            if !self.is_attacked_through(to, them, occupied) {
                steps.set(to);
            }
        }
        steps
    }

    /// What threatens the king of the side to move. All the functions that
    /// look for moves need it, so the search works it out once and hands it
    /// to them.
    pub fn king_danger(&self) -> KingDanger {
        let us = self.side_to_move;
        let them = us.flip();
        let king = self.king_square(us);
        let occupied = self.occupied();
        let mut danger = KingDanger {
            king,
            in_check: false,
            answers: Bitboard::FULL,
            pins: Pins::new(king),
        };

        // Knights and pawns can only be taken.
        let close = (knight_attacks(king) & self.pieces(them, PieceKind::Knight))
            | (pawn_attacks(us, king) & self.pieces(them, PieceKind::Pawn));
        for checker in close {
            danger.check(checker.into());
        }

        // The others may have something in between. If it is nothing, that's
        // a check. If it is one piece of ours, that piece is pinned.
        self.for_each_line(king, them, |slider, between| {
            let line = between | slider.into();
            let shields = between & occupied;
            if shields.is_empty() {
                danger.check(line);
            } else if shields.count() == 1 && !(shields & self.color(us)).is_empty() {
                danger.pins.pieces |= shields;
            }
        });
        danger
    }

    /// Finds the bishops, rooks and queens of `by` that would attack `king`
    /// if nothing stood in the way. Calls `f` with each of them and the
    /// squares in between.
    fn for_each_line(&self, king: Square, by: Color, mut f: impl FnMut(Square, Bitboard)) {
        let queens = self.pieces(by, PieceKind::Queen);
        for (attacks, kind) in [
            (
                rook_attacks as fn(Square, Bitboard) -> Bitboard,
                PieceKind::Rook,
            ),
            (bishop_attacks, PieceKind::Bishop),
        ] {
            let sliders = self.pieces(by, kind) | queens;
            for slider in attacks(king, Bitboard::EMPTY) & sliders {
                f(slider, between(king, slider));
            }
        }
    }

    /// Where the side to move has to go to give check. That is the same
    /// for all its moves, so it is only worked out once.
    pub fn check_squares(&self) -> CheckSquares {
        let us = self.side_to_move;
        let king = self.king_square(us.flip());
        let occupied = self.occupied();
        let diagonal = bishop_attacks(king, occupied);
        let straight = rook_attacks(king, occupied);
        let mut squares = CheckSquares {
            of: [
                pawn_attacks(us.flip(), king),
                knight_attacks(king),
                diagonal,
                straight,
                diagonal | straight,
                Bitboard::EMPTY,
            ],
            shields: Pins::new(king),
        };
        self.for_each_line(king, us, |_, between| {
            let shields = between & occupied;
            if shields.count() == 1 && !(shields & self.color(us)).is_empty() {
                squares.shields.pieces |= shields;
            }
        });
        squares
    }

    /// Whether a move that doesn't capture or promote gives check, without
    /// playing it. `squares` are the ones of this position.
    pub fn quiet_move_checks(&self, mv: Move, squares: &CheckSquares) -> bool {
        if mv.is_castle() {
            // Moves two pieces, so it's easier to look afterwards.
            let mut after = self.clone();
            after.make_move(mv);
            return after.in_check();
        }
        let (from, to) = (mv.from(), mv.to());
        let kind = self.piece_on(from).unwrap().kind;
        squares.of[kind.index()].contains(to) || !squares.shields.line_of(from).contains(to)
    }

    /// Finds the legal move written in UCI notation, e.g. "e2e4" or
    /// "e7e8q". Returns None if there is no such legal move.
    pub fn parse_move(&self, text: &str) -> Option<Move> {
        self.legal_moves()
            .iter()
            .copied()
            .find(|m| m.to_string() == text)
    }

    fn pawn_moves<const CAPTURES: bool>(&self, moves: &mut MoveList, danger: &KingDanger) {
        let us = self.side_to_move;
        let pawns = self.pieces(us, PieceKind::Pawn);
        let enemy = self.color(us.flip());
        let empty = !self.occupied();

        // Pushes are done for all pawns at once by shifting the whole
        // bitboard one rank forward. `back` undoes the shift to find the
        // from square again.
        let (single, double, promo_rank, back): (Bitboard, Bitboard, Bitboard, i8) = match us {
            Color::White => {
                let single = (pawns << 8) & empty;
                let double = ((single & Bitboard::rank(2)) << 8) & empty;
                (single, double, Bitboard::RANK_8, -8)
            }
            Color::Black => {
                let single = (pawns >> 8) & empty;
                let double = ((single & Bitboard::rank(5)) >> 8) & empty;
                (single, double, Bitboard::RANK_1, 8)
            }
        };
        let (single, double) = if CAPTURES {
            (single & promo_rank, Bitboard::EMPTY)
        } else {
            (single, double)
        };
        let promotions = if CAPTURES {
            &PROMOTION_PIECES[..1]
        } else {
            &PROMOTION_PIECES[..]
        };
        let from_of = |to: Square, steps: i8| Square::new((to.index() as i8 + back * steps) as u8);

        for to in single & danger.answers {
            let from = from_of(to, 1);
            if !danger.pins.line_of(from).contains(to) {
                continue;
            }
            if promo_rank.contains(to) {
                for &kind in promotions {
                    moves.push(Move::promotion(from, to, kind, false));
                }
            } else {
                moves.push(Move::new(from, to, Move::QUIET));
            }
        }
        for to in double & danger.answers {
            let from = from_of(to, 2);
            if danger.pins.line_of(from).contains(to) {
                moves.push(Move::new(from, to, Move::DOUBLE_PUSH));
            }
        }

        for from in pawns {
            let targets = enemy & danger.answers & danger.pins.line_of(from);
            for to in pawn_attacks(us, from) & targets {
                if promo_rank.contains(to) {
                    for &kind in promotions {
                        moves.push(Move::promotion(from, to, kind, true));
                    }
                } else {
                    moves.push(Move::new(from, to, Move::CAPTURE));
                }
            }
        }

        if let Some(ep) = self.en_passant {
            // Our pawns that could capture onto the en passant square are
            // the ones an enemy pawn standing there would attack.
            for from in pawn_attacks(us.flip(), ep) & pawns {
                let mv = Move::new(from, ep, Move::EN_PASSANT);
                let mut after = self.clone();
                after.make_move(mv);
                if !after.is_attacked(danger.king, us.flip()) {
                    moves.push(mv);
                }
            }
        }
    }

    /// Must not be called when in check.
    fn castling_moves(&self, moves: &mut MoveList) {
        let us = self.side_to_move;
        let them = us.flip();
        let (kingside, queenside, rank) = match us {
            Color::White => (
                CastlingRights::WHITE_KINGSIDE,
                CastlingRights::WHITE_QUEENSIDE,
                0,
            ),
            Color::Black => (
                CastlingRights::BLACK_KINGSIDE,
                CastlingRights::BLACK_QUEENSIDE,
                7,
            ),
        };
        if !self.castling.has(kingside) && !self.castling.has(queenside) {
            return;
        }

        let sq = |file| Square::from_coords(file, rank);
        let king = sq(4);
        let rook = Piece::new(us, PieceKind::Rook);
        if self.king_square(us) != king {
            return;
        }
        let empty = |files: &[u8]| files.iter().all(|&f| self.piece_on(sq(f)).is_none());
        let safe = |files: &[u8]| files.iter().all(|&f| !self.is_attacked(sq(f), them));

        // King goes e -> g, passing f. Rook goes h -> f.
        if self.castling.has(kingside)
            && self.piece_on(sq(7)) == Some(rook)
            && empty(&[5, 6])
            && safe(&[5, 6])
        {
            moves.push(Move::new(king, sq(6), Move::KING_CASTLE));
        }
        // King goes e -> c, passing d. Rook goes a -> d, passing b, so b
        // must be empty but may be attacked.
        if self.castling.has(queenside)
            && self.piece_on(sq(0)) == Some(rook)
            && empty(&[1, 2, 3])
            && safe(&[2, 3])
        {
            moves.push(Move::new(king, sq(2), Move::QUEEN_CASTLE));
        }
    }
}

/// What the other pieces have to know about their king.
pub struct KingDanger {
    king: Square,
    pub in_check: bool,
    /// Where a piece can go to end the check: onto the piece that gives it
    /// or in between. Every square when there is none, and no square
    /// against two checks at once.
    answers: Bitboard,
    /// Our pieces that shield the king.
    pins: Pins,
}

impl KingDanger {
    fn check(&mut self, answers: Bitboard) {
        self.in_check = true;
        self.answers &= answers;
    }
}

/// Pieces that shield a king from a slider. They can only move along the
/// line without opening it.
struct Pins {
    king: Square,
    pieces: Bitboard,
}

impl Pins {
    fn new(king: Square) -> Pins {
        Pins {
            king,
            pieces: Bitboard::EMPTY,
        }
    }

    /// The squares left to the piece on `sq`: all of them if it isn't one
    /// of the shields.
    fn line_of(&self, sq: Square) -> Bitboard {
        if self.pieces.contains(sq) {
            line_through(self.king, sq)
        } else {
            Bitboard::FULL
        }
    }
}

/// See `Board::check_squares`.
pub struct CheckSquares {
    /// For each kind of piece, the squares it gives check from.
    of: [Bitboard; 6],
    /// Our pieces that give check by getting out of the way.
    shields: Pins,
}

#[cfg(test)]
mod tests {
    use crate::board::Board;
    use crate::fen::STARTPOS;
    use crate::types::{Color, Piece, PieceKind, Square};

    fn sq(s: &str) -> Square {
        Square::parse(s).unwrap()
    }

    fn board(fen: &str) -> Board {
        Board::from_fen(fen).unwrap()
    }

    fn moves(fen: &str) -> Vec<String> {
        let mut list: Vec<String> = board(fen)
            .legal_moves()
            .iter()
            .map(|m| m.to_string())
            .collect();
        list.sort();
        list
    }

    fn has(fen: &str, mv: &str) -> bool {
        moves(fen).iter().any(|m| m == mv)
    }

    /// Plays a move given in UCI notation, after checking it is legal.
    fn play(b: &mut Board, text: &str) {
        let mv = *b
            .legal_moves()
            .iter()
            .find(|m| m.to_string() == text)
            .unwrap_or_else(|| panic!("{text} is not legal in {}", b.to_fen()));
        b.make_move(mv);
    }

    /// Small move counter, a simple version of `perft`.
    fn count(b: &Board, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        b.legal_moves()
            .iter()
            .map(|&mv| {
                let mut next = b.clone();
                next.make_move(mv);
                count(&next, depth - 1)
            })
            .sum()
    }

    #[test]
    fn move_counts_of_known_positions() {
        // (FEN, legal moves at depth 1) from the standard perft suite.
        let cases = [
            (STARTPOS, 20),
            (
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                48,
            ),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 14),
            (
                "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
                6,
            ),
            (
                "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
                44,
            ),
            (
                "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
                46,
            ),
        ];
        for (fen, expected) in cases {
            assert_eq!(board(fen).legal_moves().len(), expected, "{fen}");
        }
    }

    /// Follows the moves a few plies deep and compares the shortcuts with
    /// the full list.
    #[test]
    fn shortcuts_agree_with_the_full_list() {
        fn walk(b: &Board, depth: u32) {
            let all = b.legal_moves();
            assert_eq!(
                b.has_legal_move(&b.king_danger()),
                !all.is_empty(),
                "{}",
                b.to_fen()
            );
            let squares = b.check_squares();
            for &mv in &all {
                if !mv.is_capture() && mv.promoted_to().is_none() {
                    let mut next = b.clone();
                    next.make_move(mv);
                    let checks = b.quiet_move_checks(mv, &squares);
                    assert_eq!(checks, next.in_check(), "{mv} in {}", b.to_fen());
                }
            }
            let mut captures = all.clone();
            captures.retain(|mv| match mv.promoted_to() {
                Some(kind) => kind == PieceKind::Queen,
                None => mv.is_capture(),
            });
            assert!(
                b.legal_captures(&b.king_danger())
                    .iter()
                    .eq(captures.iter()),
                "{}",
                b.to_fen()
            );
            if depth > 0 {
                for &mv in &all {
                    let mut next = b.clone();
                    next.make_move(mv);
                    walk(&next, depth - 1);
                }
            }
        }
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "7k/5Q2/8/8/8/8/8/K7 b - - 0 1",
            "5k2/8/8/2N5/B2R4/8/3N1B2/R3K2R w KQ - 0 1",
            "3k4/8/8/3P4/8/3K4/3R4/8 w - - 0 1",
            "8/8/8/8/8/5k2/5p2/5K2 w - - 0 1",
        ] {
            walk(&board(fen), 2);
        }
    }

    #[test]
    fn answers_to_checks() {
        // The knight can step in between, but not go elsewhere. The king
        // can't step back along the line of the check.
        let one = "4r2k/8/8/8/8/3N4/4K3/8 w - - 0 1";
        assert!(has(one, "d3e5"));
        assert!(!has(one, "d3c5"));
        assert!(!has(one, "e2e1"));
        // Against two checks only the king moves.
        let two = "4r2k/8/8/8/8/3Q2n1/4K3/8 w - - 0 1";
        assert!(moves(two).iter().all(|m| m.starts_with("e2")));
    }

    #[test]
    fn pinned_pieces_stay_on_the_line() {
        let fen = "4r2k/8/8/b7/8/2P5/4R3/4K3 w - - 0 1";
        assert!(has(fen, "e2e8"));
        assert!(!has(fen, "e2d2"));
        // The pawn shields the king too, and can't push out of the way.
        assert!(!has(fen, "c3c4"));
    }

    #[test]
    fn deeper_counts_from_start() {
        let b = Board::startpos();
        assert_eq!(count(&b, 2), 400);
        assert_eq!(count(&b, 3), 8_902);
    }

    #[test]
    fn deeper_counts_kiwipete() {
        let b = board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        assert_eq!(count(&b, 2), 2_039);
    }

    #[test]
    fn castling_both_sides() {
        let fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
        assert!(has(fen, "e1g1"));
        assert!(has(fen, "e1c1"));

        let mut b = board(fen);
        play(&mut b, "e1g1");
        assert_eq!(
            b.piece_on(sq("g1")),
            Some(Piece::new(Color::White, PieceKind::King))
        );
        assert_eq!(
            b.piece_on(sq("f1")),
            Some(Piece::new(Color::White, PieceKind::Rook))
        );
        assert_eq!(b.piece_on(sq("h1")), None);
        assert_eq!(b.castling.to_string(), "kq");

        play(&mut b, "e8c8");
        assert_eq!(
            b.piece_on(sq("c8")),
            Some(Piece::new(Color::Black, PieceKind::King))
        );
        assert_eq!(
            b.piece_on(sq("d8")),
            Some(Piece::new(Color::Black, PieceKind::Rook))
        );
        assert_eq!(b.castling.to_string(), "-");
    }

    #[test]
    fn no_castling_out_of_or_through_check() {
        // Rook on e8 gives check: no castling at all.
        assert!(!has("4r1k1/8/8/8/8/8/8/R3K2R w KQ - 0 1", "e1g1"));
        assert!(!has("4r1k1/8/8/8/8/8/8/R3K2R w KQ - 0 1", "e1c1"));
        // Rook on f8 covers f1, which the king passes on the way to g1.
        assert!(!has("5rk1/8/8/8/8/8/8/R3K2R w KQ - 0 1", "e1g1"));
        assert!(has("5rk1/8/8/8/8/8/8/R3K2R w KQ - 0 1", "e1c1"));
        // b1 attacked is fine for queenside: only the rook crosses it.
        assert!(has("1r4k1/8/8/8/8/8/8/R3K2R w KQ - 0 1", "e1c1"));
        // But b1 occupied is not.
        assert!(!has("6k1/8/8/8/8/8/8/RN2K2R w KQ - 0 1", "e1c1"));
    }

    #[test]
    fn rook_moves_and_captures_remove_rights() {
        let mut b = board("r3k2r/8/8/8/8/8/6b1/R3K2R b KQkq - 0 1");
        play(&mut b, "g2h1"); // bishop captures the h1 rook
        assert_eq!(b.castling.to_string(), "Qkq");
        play(&mut b, "a1b1"); // the other white rook moves
        assert_eq!(b.castling.to_string(), "kq");
        play(&mut b, "h8h2"); // a black rook moves
        assert_eq!(b.castling.to_string(), "q");
    }

    #[test]
    fn en_passant() {
        let mut b = board("4k3/8/8/8/1p6/8/P7/4K3 w - - 0 1");
        play(&mut b, "a2a4");
        assert_eq!(b.en_passant, Some(sq("a3")));
        play(&mut b, "b4a3");
        assert_eq!(b.piece_on(sq("a4")), None, "captured pawn is removed");
        assert_eq!(
            b.piece_on(sq("a3")),
            Some(Piece::new(Color::Black, PieceKind::Pawn))
        );
    }

    #[test]
    fn en_passant_that_exposes_the_king() {
        // Taking en passant would remove both pawns from rank 5 and let
        // the rook on h5 hit the king on a5.
        assert!(!has("8/8/8/KPp4r/8/8/8/6k1 w - c6 0 1", "b5c6"));
    }

    #[test]
    fn promotions() {
        let fen = "1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1";
        for p in ["a7a8q", "a7a8r", "a7a8b", "a7a8n", "a7b8q", "a7b8n"] {
            assert!(has(fen, p), "{p}");
        }
        let mut b = board(fen);
        play(&mut b, "a7b8n");
        assert_eq!(
            b.piece_on(sq("b8")),
            Some(Piece::new(Color::White, PieceKind::Knight))
        );
        assert_eq!(b.pieces(Color::White, PieceKind::Pawn).count(), 0);
    }

    #[test]
    fn pinned_piece_cannot_leave_the_line() {
        // The e4 knight is pinned by the e8 rook against the e1 king.
        let list = moves("4r1k1/8/8/8/4N3/8/8/4K3 w - - 0 1");
        assert!(!list.iter().any(|m| m.starts_with("e4")));
    }

    #[test]
    fn checkmate_and_stalemate_have_no_moves() {
        // Fool's mate.
        let mate = board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3");
        assert!(mate.in_check());
        assert_eq!(mate.legal_moves().len(), 0);

        let stalemate = board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
        assert!(!stalemate.in_check());
        assert_eq!(stalemate.legal_moves().len(), 0);
    }

    #[test]
    fn counters_update() {
        let mut b = Board::startpos();
        play(&mut b, "g1f3");
        assert_eq!((b.halfmove_clock, b.fullmove_number), (1, 1));
        play(&mut b, "g8f6");
        assert_eq!((b.halfmove_clock, b.fullmove_number), (2, 2));
        play(&mut b, "e2e4");
        assert_eq!(b.halfmove_clock, 0);
        assert_eq!(b.side_to_move, Color::Black);
    }

    #[test]
    fn legal_captures() {
        assert_eq!(
            Board::startpos()
                .legal_captures(&Board::startpos().king_danger())
                .len(),
            0
        );
        // Kiwipete has 8 captures at the root.
        let kiwi = board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        assert_eq!(kiwi.legal_captures(&kiwi.king_danger()).len(), 8);
        // Pawn on b7 can push to b8 or take on a8 or c8. Only the queen
        // promotions are kept: b8q, bxa8q, bxc8q. Plus Rxa8 (the rook on
        // a1 sees a8 up the open file).
        let promo = board("r1n1k3/1P6/8/8/8/8/8/R3K3 w - - 0 1");
        let mut found: Vec<String> = promo
            .legal_captures(&promo.king_danger())
            .iter()
            .map(|m| m.to_string())
            .collect();
        found.sort();
        assert_eq!(found, ["a1a8", "b7a8q", "b7b8q", "b7c8q"]);
    }

    #[test]
    fn attacked_squares() {
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            crate::fen::STARTPOS,
        ] {
            let b = board(fen);
            for by in Color::ALL {
                let attacked = b.attacked_by(by);
                for sq in crate::bitboard::Bitboard::FULL {
                    assert_eq!(attacked.contains(sq), b.is_attacked(sq, by), "{fen} {sq}");
                }
            }
        }
    }
}
