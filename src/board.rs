//! The board: where every piece is, plus the rest of the game state
//! (side to move, castling rights, en passant square, move counters).

use std::fmt;

use crate::bitboard::Bitboard;
use crate::psqt::{PHASE_WEIGHTS, Score, piece_score};
use crate::types::{Color, Piece, PieceKind, Square};
use crate::zobrist::piece_key;

/// Castling rights as four flags packed into a byte.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CastlingRights(pub u8);

impl CastlingRights {
    pub const WHITE_KINGSIDE: u8 = 1;
    pub const WHITE_QUEENSIDE: u8 = 2;
    pub const BLACK_KINGSIDE: u8 = 4;
    pub const BLACK_QUEENSIDE: u8 = 8;

    pub const NONE: CastlingRights = CastlingRights(0);
    pub const ALL: CastlingRights = CastlingRights(15);

    pub fn has(self, flag: u8) -> bool {
        self.0 & flag != 0
    }
}

impl fmt::Display for CastlingRights {
    /// FEN style: "KQkq", a subset of it, or "-".
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.0 == 0 {
            return write!(f, "-");
        }
        let flags = [
            (Self::WHITE_KINGSIDE, 'K'),
            (Self::WHITE_QUEENSIDE, 'Q'),
            (Self::BLACK_KINGSIDE, 'k'),
            (Self::BLACK_QUEENSIDE, 'q'),
        ];
        for (flag, c) in flags {
            if self.has(flag) {
                write!(f, "{c}")?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Board {
    /// One bitboard per piece kind, both colors together.
    pieces: [Bitboard; 6],
    /// One bitboard per color, all kinds together.
    colors: [Bitboard; 2],
    /// Square-centric copy of the same information, so "what is on e4?"
    /// is a single array lookup instead of a scan over the bitboards. One
    /// byte per square, because the search copies the board for every move.
    mailbox: [Option<Piece>; 64],
    /// The pieces' part of the position's hash, see `zobrist`.
    pieces_key: u64,

    pub side_to_move: Color,
    pub castling: CastlingRights,
    /// The square a pawn skipped over on the last move, if it was a
    /// double push. An enemy pawn may capture onto it.
    pub en_passant: Option<Square>,
    /// Plies since the last capture or pawn move, for the 50-move rule.
    pub halfmove_clock: u32,
    /// Starts at 1, goes up after each black move.
    pub fullmove_number: u32,
}

impl Board {
    pub fn empty() -> Board {
        Board {
            pieces: [Bitboard::EMPTY; 6],
            colors: [Bitboard::EMPTY; 2],
            mailbox: [None; 64],
            pieces_key: 0,
            side_to_move: Color::White,
            castling: CastlingRights::NONE,
            en_passant: None,
            halfmove_clock: 0,
            fullmove_number: 1,
        }
    }

    pub fn startpos() -> Board {
        use PieceKind::*;
        let mut board = Board::empty();
        let back_rank = [Rook, Knight, Bishop, Queen, King, Bishop, Knight, Rook];
        for file in 0..8 {
            let kind = back_rank[file as usize];
            board.put(Square::from_coords(file, 0), Piece::new(Color::White, kind));
            board.put(Square::from_coords(file, 1), Piece::new(Color::White, Pawn));
            board.put(Square::from_coords(file, 6), Piece::new(Color::Black, Pawn));
            board.put(Square::from_coords(file, 7), Piece::new(Color::Black, kind));
        }
        board.castling = CastlingRights::ALL;
        board
    }

    /// Places a piece on an empty square.
    pub fn put(&mut self, sq: Square, piece: Piece) {
        debug_assert!(self.piece_on(sq).is_none(), "square {sq} is occupied");
        self.pieces[piece.kind.index()].set(sq);
        self.colors[piece.color.index()].set(sq);
        self.mailbox[sq.index()] = Some(piece);
        self.pieces_key ^= piece_key(piece, sq);
    }

    /// Removes and returns whatever is on the square.
    pub fn remove(&mut self, sq: Square) -> Option<Piece> {
        let piece = self.piece_on(sq)?;
        self.mailbox[sq.index()] = None;
        self.pieces[piece.kind.index()].clear(sq);
        self.colors[piece.color.index()].clear(sq);
        self.pieces_key ^= piece_key(piece, sq);
        Some(piece)
    }

    /// What is on each square.
    pub fn mailbox(&self) -> &[Option<Piece>; 64] {
        &self.mailbox
    }

    pub(crate) fn pieces_key(&self) -> u64 {
        self.pieces_key
    }

    /// Sum of what all the pieces are worth on their squares, white minus
    /// black, see `psqt`.
    pub fn piece_scores(&self) -> Score {
        let mut sum = Score::ZERO;
        for sq in self.occupied() {
            sum += self
                .piece_on(sq)
                .map_or(Score::ZERO, |p| piece_score(p, sq));
        }
        sum
    }

    /// `MAX_PHASE` with all the pieces on the board, 0 with only kings
    /// and pawns. Early promotions can take it above the maximum.
    pub fn phase(&self) -> i32 {
        let weight = |kind| PHASE_WEIGHTS[kind as usize] * self.kind(kind).count() as i32;
        PieceKind::ALL.into_iter().map(weight).sum()
    }

    pub fn piece_on(&self, sq: Square) -> Option<Piece> {
        self.mailbox[sq.index()]
    }

    /// All pieces of one kind, both colors.
    pub fn kind(&self, kind: PieceKind) -> Bitboard {
        self.pieces[kind.index()]
    }

    /// All pieces of one color.
    pub fn color(&self, color: Color) -> Bitboard {
        self.colors[color.index()]
    }

    /// Pieces of one color and kind, e.g. the white knights.
    pub fn pieces(&self, color: Color, kind: PieceKind) -> Bitboard {
        self.colors[color.index()] & self.pieces[kind.index()]
    }

    /// Whether a color has anything besides its king and pawns.
    pub fn has_pieces(&self, color: Color) -> bool {
        let king_and_pawns = self.kind(PieceKind::King) | self.kind(PieceKind::Pawn);
        self.color(color) & king_and_pawns != self.color(color)
    }

    pub fn occupied(&self) -> Bitboard {
        self.colors[0] | self.colors[1]
    }

    pub fn king_square(&self, color: Color) -> Square {
        self.pieces(color, PieceKind::King)
            .lsb()
            .expect("every position has a king of each color")
    }
}

/// Prints the board as a grid with rank 8 on top, then the game state.
impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for rank in (0..8).rev() {
            write!(f, "{} ", rank + 1)?;
            for file in 0..8 {
                let c = self
                    .piece_on(Square::from_coords(file, rank))
                    .map_or('.', Piece::to_char);
                write!(f, " {c}")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "   a b c d e f g h")?;
        writeln!(f)?;
        let side = match self.side_to_move {
            Color::White => "white",
            Color::Black => "black",
        };
        let ep = self.en_passant.map_or("-".to_string(), |s| s.to_string());
        writeln!(f, "Side to move: {side}")?;
        writeln!(f, "Castling: {}", self.castling)?;
        write!(f, "En passant: {ep}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sq(s: &str) -> Square {
        Square::parse(s).unwrap()
    }

    #[test]
    fn startpos_layout() {
        let b = Board::startpos();
        assert_eq!(b.occupied().count(), 32);
        assert_eq!(b.color(Color::White).count(), 16);
        assert_eq!(b.color(Color::Black).count(), 16);
        assert_eq!(b.kind(PieceKind::Pawn).count(), 16);
        assert_eq!(b.pieces(Color::White, PieceKind::Pawn), Bitboard::rank(1));
        assert_eq!(b.pieces(Color::Black, PieceKind::Pawn), Bitboard::rank(6));
        assert_eq!(
            b.piece_on(sq("e1")),
            Some(Piece::new(Color::White, PieceKind::King))
        );
        assert_eq!(
            b.piece_on(sq("d8")),
            Some(Piece::new(Color::Black, PieceKind::Queen))
        );
        assert_eq!(b.piece_on(sq("e4")), None);
        assert_eq!(b.king_square(Color::Black), sq("e8"));
        assert_eq!(b.castling, CastlingRights::ALL);
    }

    #[test]
    fn bitboards_and_mailbox_agree() {
        let b = Board::startpos();
        for i in 0..64 {
            let s = Square::new(i);
            match b.piece_on(s) {
                Some(p) => assert!(b.pieces(p.color, p.kind).contains(s)),
                None => assert!(!b.occupied().contains(s)),
            }
        }
    }

    #[test]
    fn put_and_remove() {
        let mut b = Board::empty();
        let knight = Piece::new(Color::Black, PieceKind::Knight);
        b.put(sq("f6"), knight);
        assert!(b.pieces(Color::Black, PieceKind::Knight).contains(sq("f6")));
        assert_eq!(b.remove(sq("f6")), Some(knight));
        assert!(b.occupied().is_empty());
        assert_eq!(b.remove(sq("f6")), None);
    }

    #[test]
    fn display_startpos() {
        let text = Board::startpos().to_string();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "8  r n b q k b n r");
        assert_eq!(lines[7], "1  R N B Q K B N R");
        assert!(text.contains("Castling: KQkq"));
    }
}
