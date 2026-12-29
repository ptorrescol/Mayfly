//! Reading and writing positions in FEN (Forsyth-Edwards Notation).
//!
//! A FEN string has six space-separated fields, for example the start
//! position:
//!
//! ```text
//! rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
//! ```
//!
//! 1. Piece placement, rank 8 first, ranks separated by '/'. Letters are
//!    pieces (uppercase = white), digits are runs of empty squares.
//! 2. Side to move: 'w' or 'b'.
//! 3. Castling rights: any of "KQkq", or '-'.
//! 4. En passant target square, or '-'.
//! 5. Halfmove clock.
//! 6. Fullmove number.
//!
//! The last two are often left out (e.g. in test suites), so they are
//! optional here and default to 0 and 1.

use std::fmt;

use crate::board::{Board, CastlingRights};
use crate::types::{Color, Piece, PieceKind, Square};

pub const STARTPOS: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FenError {
    WrongFieldCount(usize),
    WrongRankCount(usize),
    BadRankLength(usize),
    BadPiece(char),
    PawnOnBackRank,
    BadKingCount,
    TooManyPieces,
    KingCanBeTaken,
    BadSideToMove(String),
    BadCastling(String),
    BadEnPassant(String),
    BadCounter(String),
}

impl fmt::Display for FenError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            FenError::WrongFieldCount(n) => write!(f, "expected 4 to 6 fields, got {n}"),
            FenError::WrongRankCount(n) => write!(f, "expected 8 ranks, got {n}"),
            FenError::BadRankLength(r) => write!(f, "rank {r} does not add up to 8 squares"),
            FenError::BadPiece(c) => write!(f, "unknown piece letter '{c}'"),
            FenError::PawnOnBackRank => write!(f, "pawn on the first or last rank"),
            FenError::BadKingCount => write!(f, "each side needs exactly one king"),
            FenError::TooManyPieces => write!(f, "a side has more than 16 pieces"),
            FenError::KingCanBeTaken => write!(f, "the side to move could take the king"),
            FenError::BadSideToMove(s) => write!(f, "side to move must be 'w' or 'b', got '{s}'"),
            FenError::BadCastling(s) => write!(f, "bad castling field '{s}'"),
            FenError::BadEnPassant(s) => write!(f, "bad en passant square '{s}'"),
            FenError::BadCounter(s) => write!(f, "bad move counter '{s}'"),
        }
    }
}

impl std::error::Error for FenError {}

impl Board {
    pub fn from_fen(fen: &str) -> Result<Board, FenError> {
        let fields: Vec<&str> = fen.split_whitespace().collect();
        if !(4..=6).contains(&fields.len()) {
            return Err(FenError::WrongFieldCount(fields.len()));
        }

        let mut board = Board::empty();
        parse_placement(&mut board, fields[0])?;

        board.side_to_move = match fields[1] {
            "w" => Color::White,
            "b" => Color::Black,
            s => return Err(FenError::BadSideToMove(s.to_string())),
        };

        board.castling = parse_castling(fields[2])?;
        board.en_passant = parse_en_passant(fields[3], &board)?;

        // Then it would really be the other side's turn.
        let us = board.side_to_move;
        if board.is_attacked(board.king_square(us.flip()), us) {
            return Err(FenError::KingCanBeTaken);
        }

        let counter = |s: &str| {
            s.parse::<u32>()
                .map_err(|_| FenError::BadCounter(s.to_string()))
        };
        if let Some(s) = fields.get(4) {
            board.halfmove_clock = counter(s)?;
        }
        if let Some(s) = fields.get(5) {
            board.fullmove_number = counter(s)?;
        }

        Ok(board)
    }

    pub fn to_fen(&self) -> String {
        let mut placement = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match self.piece_on(Square::from_coords(file, rank)) {
                    Some(piece) => {
                        if empty > 0 {
                            placement.push_str(&empty.to_string());
                            empty = 0;
                        }
                        placement.push(piece.to_char());
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                placement.push_str(&empty.to_string());
            }
            if rank > 0 {
                placement.push('/');
            }
        }

        let side = match self.side_to_move {
            Color::White => 'w',
            Color::Black => 'b',
        };
        let ep = self.en_passant.map_or("-".to_string(), |s| s.to_string());

        format!(
            "{placement} {side} {} {ep} {} {}",
            self.castling, self.halfmove_clock, self.fullmove_number
        )
    }
}

fn parse_placement(board: &mut Board, field: &str) -> Result<(), FenError> {
    let ranks: Vec<&str> = field.split('/').collect();
    if ranks.len() != 8 {
        return Err(FenError::WrongRankCount(ranks.len()));
    }

    // FEN lists rank 8 first, so the i-th group is rank 8 - i.
    for (i, rank_text) in ranks.iter().enumerate() {
        let rank = 7 - i as u8;
        let mut file = 0u8;
        for c in rank_text.chars() {
            if let Some(n) = c.to_digit(10) {
                if n == 0 || n > 8 {
                    return Err(FenError::BadRankLength(rank as usize + 1));
                }
                file += n as u8;
            } else {
                let piece = Piece::from_char(c).ok_or(FenError::BadPiece(c))?;
                if file >= 8 {
                    return Err(FenError::BadRankLength(rank as usize + 1));
                }
                if piece.kind == PieceKind::Pawn && (rank == 0 || rank == 7) {
                    return Err(FenError::PawnOnBackRank);
                }
                board.put(Square::from_coords(file, rank), piece);
                file += 1;
            }
            if file > 8 {
                return Err(FenError::BadRankLength(rank as usize + 1));
            }
        }
        if file != 8 {
            return Err(FenError::BadRankLength(rank as usize + 1));
        }
    }

    for color in Color::ALL {
        if board.pieces(color, PieceKind::King).count() != 1 {
            return Err(FenError::BadKingCount);
        }
        if board.color(color).count() > 16 {
            return Err(FenError::TooManyPieces);
        }
    }
    Ok(())
}

fn parse_castling(field: &str) -> Result<CastlingRights, FenError> {
    if field == "-" {
        return Ok(CastlingRights::NONE);
    }
    let mut rights = 0u8;
    for c in field.chars() {
        let flag = match c {
            'K' => CastlingRights::WHITE_KINGSIDE,
            'Q' => CastlingRights::WHITE_QUEENSIDE,
            'k' => CastlingRights::BLACK_KINGSIDE,
            'q' => CastlingRights::BLACK_QUEENSIDE,
            _ => return Err(FenError::BadCastling(field.to_string())),
        };
        if rights & flag != 0 {
            return Err(FenError::BadCastling(field.to_string()));
        }
        rights |= flag;
    }
    Ok(CastlingRights(rights))
}

fn parse_en_passant(field: &str, board: &Board) -> Result<Option<Square>, FenError> {
    if field == "-" {
        return Ok(None);
    }
    let sq = Square::parse(field).ok_or_else(|| FenError::BadEnPassant(field.to_string()))?;
    // If white is to move, black just double-pushed, so the target is on
    // rank 6. And the other way round.
    let us = board.side_to_move;
    let (expected_rank, from_rank, pawn_rank) = match us {
        Color::White => (5, 6, 4),
        Color::Black => (2, 1, 3),
    };
    if sq.rank() != expected_rank {
        return Err(FenError::BadEnPassant(field.to_string()));
    }
    // Without the pawn that just moved there is nothing to take. Some
    // programs get this wrong, so ignore the square then.
    let on = |rank| board.piece_on(Square::from_coords(sq.file(), rank));
    let pawn = Piece::new(us.flip(), PieceKind::Pawn);
    let possible =
        on(from_rank).is_none() && on(expected_rank).is_none() && on(pawn_rank) == Some(pawn);
    Ok(possible.then_some(sq))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sq(s: &str) -> Square {
        Square::parse(s).unwrap()
    }

    #[test]
    fn startpos_matches_hand_built_board() {
        assert_eq!(Board::from_fen(STARTPOS).unwrap(), Board::startpos());
    }

    #[test]
    fn round_trips() {
        let fens = [
            STARTPOS,
            // Kiwipete, the classic perft test position.
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b Kq - 13 37",
        ];
        for fen in fens {
            assert_eq!(Board::from_fen(fen).unwrap().to_fen(), fen);
        }
    }

    #[test]
    fn reads_every_field() {
        let b = Board::from_fen("4k3/8/8/3pP3/8/8/8/4K2R w K d6 3 42").unwrap();
        assert_eq!(b.side_to_move, Color::White);
        assert!(b.castling.has(CastlingRights::WHITE_KINGSIDE));
        assert!(!b.castling.has(CastlingRights::BLACK_QUEENSIDE));
        assert_eq!(b.en_passant, Some(sq("d6")));
        assert_eq!(b.halfmove_clock, 3);
        assert_eq!(b.fullmove_number, 42);
        assert_eq!(
            b.piece_on(sq("e5")),
            Some(Piece::new(Color::White, PieceKind::Pawn))
        );
        assert_eq!(
            b.piece_on(sq("h1")),
            Some(Piece::new(Color::White, PieceKind::Rook))
        );
    }

    #[test]
    fn counters_are_optional() {
        let b = Board::from_fen("4k3/8/8/8/8/8/8/4K3 b - -").unwrap();
        assert_eq!(b.side_to_move, Color::Black);
        assert_eq!(b.halfmove_clock, 0);
        assert_eq!(b.fullmove_number, 1);
    }

    #[test]
    fn rejects_impossible_positions() {
        let error = |fen| Board::from_fen(fen).unwrap_err();
        for fen in [
            "4k3/8/8/8/8/8/4R3/4K3 w - - 0 1",
            "8/8/8/3kK3/8/8/8/8 w - - 0 1",
        ] {
            assert_eq!(error(fen), FenError::KingCanBeTaken);
        }
        let crowd = "4k3/8/8/8/NNNNNNNN/8/PPPPPPPP/4K3 w - - 0 1";
        assert_eq!(error(crowd), FenError::TooManyPieces);
    }

    #[test]
    fn en_passant_needs_a_pawn_to_take() {
        let square = |fen| Board::from_fen(fen).unwrap().en_passant;
        assert_eq!(square("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"), Some(sq("d6")));
        assert_eq!(square("4k3/8/8/4P3/8/8/8/4K3 w - d6 0 1"), None);
        assert_eq!(square("4k3/8/8/3PP3/8/8/8/4K3 w - d6 0 1"), None);
        assert_eq!(square("4k3/8/3n4/3pP3/8/8/8/4K3 w - d6 0 1"), None);
        assert_eq!(square("4k3/3n4/8/3pP3/8/8/8/4K3 w - d6 0 1"), None);
    }

    #[test]
    fn rejects_bad_input() {
        let bad = [
            ("", FenError::WrongFieldCount(0)),
            ("8/8/8/8/8/8/8 w - -", FenError::WrongRankCount(7)),
            ("4k3/8/8/8/8/8/8/4K2 w - -", FenError::BadRankLength(1)),
            ("4k3/8/8/8/8/8/8/4K4 w - -", FenError::BadRankLength(1)),
            ("4k3/8/8/8/8/8/8/4KX2 w - -", FenError::BadPiece('X')),
            ("4k3/8/8/8/8/8/8/4K2P w - -", FenError::PawnOnBackRank),
            ("8/8/8/8/8/8/8/4K3 w - -", FenError::BadKingCount),
            (
                "4k3/8/8/8/8/8/8/4K3 x - -",
                FenError::BadSideToMove("x".into()),
            ),
            (
                "4k3/8/8/8/8/8/8/4K3 w KK -",
                FenError::BadCastling("KK".into()),
            ),
            (
                "4k3/8/8/8/8/8/8/4K3 w - e3",
                FenError::BadEnPassant("e3".into()),
            ),
            (
                "4k3/8/8/8/8/8/8/4K3 w - - x 1",
                FenError::BadCounter("x".into()),
            ),
        ];
        for (fen, err) in bad {
            assert_eq!(Board::from_fen(fen), Err(err), "{fen}");
        }
    }
}
