//! Zobrist hashing: a 64-bit fingerprint for a position, used to notice
//! when one comes back.
//!
//! Every (piece, square) pair gets a random number, and a position's key
//! is all of its numbers XORed together. XOR undoes itself, so moving a
//! piece only takes two operations: XOR the old square out and the new
//! one in. Two different positions could share a key, but with 64 bits
//! that is too unlikely to matter.

use crate::attacks::pawn_attacks;
use crate::board::Board;
use crate::moves::Move;
use crate::types::{Color, Piece, PieceKind, Square};

struct Keys {
    pieces: [[[u64; 64]; 6]; 2],
    castling: [u64; 16],
    en_passant_file: [u64; 8],
    black_to_move: u64,
}

/// Generated at compile time, from a fixed seed.
static KEYS: Keys = {
    let mut keys = Keys {
        pieces: [[[0; 64]; 6]; 2],
        castling: [0; 16],
        en_passant_file: [0; 8],
        black_to_move: 0,
    };
    let mut n = 0;
    // `for` isn't allowed in constants, hence the while loops.
    let mut i = 0;
    while i < 2 * 6 * 64 {
        keys.pieces[i / (6 * 64)][i / 64 % 6][i % 64] = random(n);
        n += 1;
        i += 1;
    }
    let mut i = 0;
    while i < 16 {
        keys.castling[i] = random(n);
        n += 1;
        i += 1;
    }
    let mut i = 0;
    while i < 8 {
        keys.en_passant_file[i] = random(n);
        n += 1;
        i += 1;
    }
    keys.black_to_move = random(n);
    keys
};

/// The n-th number of the SplitMix64 generator.
const fn random(n: u64) -> u64 {
    let mut z = (n + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(crate) fn piece_key(piece: Piece, sq: Square) -> u64 {
    KEYS.pieces[piece.color.index()][piece.kind.index()][sq.index()]
}

impl Board {
    /// The position's key. Equal keys mean the same position as far as
    /// the repetition rule goes, so the move counters are left out.
    pub fn hash(&self) -> u64 {
        let mut key = self.pieces_key() ^ KEYS.castling[self.castling.0 as usize];
        if self.side_to_move == Color::Black {
            key ^= KEYS.black_to_move;
        }
        // The en passant square is set after every double push, but it
        // only makes a difference if a pawn is there to capture.
        if let Some(sq) = self.en_passant {
            let us = self.side_to_move;
            let capturers = pawn_attacks(us.flip(), sq) & self.pieces(us, PieceKind::Pawn);
            if !capturers.is_empty() {
                key ^= KEYS.en_passant_file[sq.file() as usize];
            }
        }
        key
    }

    /// The key after `mv`, without playing it. Only a guess: it leaves out
    /// castling rights, en passant and the rook's part in castling.
    pub fn likely_hash_after(&self, mv: Move) -> u64 {
        let (from, to) = (mv.from(), mv.to());
        let piece = self.piece_on(from).unwrap();
        let after = Piece::new(piece.color, mv.promoted_to().unwrap_or(piece.kind));
        let captured = self.piece_on(to).map_or(0, |piece| piece_key(piece, to));
        self.pieces_key()
            ^ KEYS.castling[self.castling.0 as usize]
            ^ piece_key(piece, from)
            ^ piece_key(after, to)
            ^ captured
            ^ match self.side_to_move {
                Color::White => KEYS.black_to_move,
                Color::Black => 0,
            }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn after(moves: &str) -> Board {
        let mut board = Board::startpos();
        for text in moves.split_whitespace() {
            board.make_move(board.parse_move(text).unwrap());
        }
        board
    }

    fn hash(fen: &str) -> u64 {
        Board::from_fen(fen).unwrap().hash()
    }

    #[test]
    fn guesses_the_key_of_ordinary_moves() {
        let board = after("e2e4 d7d5 g1f3");
        for text in ["d5e4", "b8c6", "a7a6", "c8g4"] {
            let mv = board.parse_move(text).unwrap();
            let mut next = board.clone();
            next.make_move(mv);
            assert_eq!(board.likely_hash_after(mv), next.hash(), "{text}");
        }
    }

    #[test]
    fn same_position_by_another_route() {
        assert_eq!(
            after("g1f3 g8f6 b1c3").hash(),
            after("b1c3 g8f6 g1f3").hash()
        );
        assert_eq!(
            after("g1f3 g8f6 f3g1 f6g8").hash(),
            Board::startpos().hash()
        );
    }

    #[test]
    fn updated_key_matches_one_from_scratch() {
        // Castling, captures, en passant and a promotion on the way.
        let line = "e2e4 g8f6 e4e5 d7d5 e5d6 g7g6 d6c7 f8g7 g1f3 e8g8 c7b8q a8b8 f1e2 b8a8 e1g1";
        for n in 1..=line.split_whitespace().count() {
            let moves: Vec<&str> = line.split_whitespace().take(n).collect();
            let board = after(&moves.join(" "));
            assert_eq!(board.hash(), hash(&board.to_fen()), "after {n} moves");
        }
    }

    #[test]
    fn passing_updates_the_key() {
        // With an en passant capture that is gone after the pass.
        let mut board = after("e2e4 g8f6 e4e5 d7d5");
        let before = board.hash();
        board.pass();
        assert_ne!(board.hash(), before);
        assert_eq!(board.hash(), hash(&board.to_fen()));
        assert_eq!(board.side_to_move, Color::Black);
        assert_eq!(board.en_passant, None);
    }

    #[test]
    fn state_changes_the_key() {
        let all = hash("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
        assert_ne!(all, hash("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1"));
        assert_ne!(all, hash("r3k2r/8/8/8/8/8/8/R3K2R w Qkq - 0 1"));
        assert_eq!(all, hash("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 30 40"));
    }

    #[test]
    fn en_passant_counts_only_when_possible() {
        // Nobody can take on e3.
        assert_eq!(
            hash("4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1"),
            hash("4k3/8/8/8/4P3/8/8/4K3 b - - 0 1")
        );
        // The pawn on d4 can.
        assert_ne!(
            hash("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1"),
            hash("4k3/8/8/8/3pP3/8/8/4K3 b - - 0 1")
        );
    }
}
