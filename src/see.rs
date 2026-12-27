//! Static exchange evaluation: does a capture lose material?
//!
//! Taking a protected pawn with a queen wins a pawn and loses a queen.
//! To see that without searching, play out all the captures on that one
//! square in the head: both sides keep taking back with their cheapest
//! piece, and either can stop as soon as going on would cost it more.
//!
//! It only looks at that one square. Pins, checks and threats elsewhere
//! on the board are ignored, so a real sacrifice also counts as losing.
//! Working out whether it's worth it is up to the search.

use crate::attacks::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks};
use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::moves::Move;
use crate::types::{Color, PieceKind, Square};

/// Rounder than the evaluation's values, and with knight and bishop
/// worth the same: swapping one for the other is not a loss.
const VALUES: [i32; 6] = [100, 300, 300, 500, 900, 10_000];

/// True if `mv` is a capture that ends up losing material. Promotions
/// never count as losing.
pub fn loses_material(board: &Board, mv: Move) -> bool {
    mv.is_capture() && mv.promoted_to().is_none() && !gains(board, mv, 0)
}

/// True if `mv` wins at least `goal` once all the captures on its target
/// square are done. With a goal below zero that much may be lost. Works
/// for any move: a quiet one may put the piece where it can be taken.
pub fn gains(board: &Board, mv: Move, goal: i32) -> bool {
    if mv.is_castle() {
        return goal <= 0;
    }
    let (from, to) = (mv.from(), mv.to());
    let value_on = |sq| {
        board
            .piece_on(sq)
            .map_or(0, |piece| VALUES[piece.kind.index()])
    };
    // In en passant the target square is empty, and the pawn stands
    // beside the one that takes it.
    let mut won = if mv.is_en_passant() {
        VALUES[PieceKind::Pawn.index()]
    } else {
        value_on(to)
    };
    let mut moved = value_on(from);
    if let Some(kind) = mv.promoted_to() {
        moved = VALUES[kind.index()];
        won += moved - VALUES[PieceKind::Pawn.index()];
    }

    // If even keeping the piece isn't enough, nothing is.
    if won < goal {
        return false;
    }
    // What is won if the piece is lost in return. If that is still enough,
    // nothing the opponent does can change it.
    let mut balance = won - goal - moved;
    if balance >= 0 {
        return true;
    }

    let mut occupied = board.occupied();
    occupied.clear(from);
    if mv.is_en_passant() {
        occupied.clear(Square::from_coords(to.file(), from.rank()));
    }
    let diagonal = board.kind(PieceKind::Bishop) | board.kind(PieceKind::Queen);
    let straight = board.kind(PieceKind::Rook) | board.kind(PieceKind::Queen);
    let mut attackers = attackers_to(board, to, occupied);

    // `side` is to take back. It is the one losing the exchange if it
    // can't. `balance` is always from the other side's point of view and
    // assumes that the piece now on the square gets taken.
    let mut side = board.side_to_move.flip();
    loop {
        attackers &= occupied;
        let Some((kind, sq)) = cheapest(board, attackers, side) else {
            break;
        };
        // The king can't take a piece that is still protected.
        if kind == PieceKind::King && !(attackers & board.color(side.flip())).is_empty() {
            break;
        }
        occupied.clear(sq);
        // Whatever stood behind that piece can now reach the square too.
        if matches!(kind, PieceKind::Pawn | PieceKind::Bishop | PieceKind::Queen) {
            attackers |= bishop_attacks(to, occupied) & diagonal;
        }
        if matches!(kind, PieceKind::Rook | PieceKind::Queen) {
            attackers |= rook_attacks(to, occupied) & straight;
        }

        side = side.flip();
        // Breaking even is good enough for the side that started, but
        // the other one has to come out ahead. The -1 takes care of that.
        balance = -balance - 1 - VALUES[kind.index()];
        if balance >= 0 {
            // Ahead even if this piece is lost as well.
            break;
        }
    }
    side != board.side_to_move
}

/// All pieces of both sides that attack `sq`.
fn attackers_to(board: &Board, sq: Square, occupied: Bitboard) -> Bitboard {
    let queens = board.kind(PieceKind::Queen);
    (pawn_attacks(Color::Black, sq) & board.pieces(Color::White, PieceKind::Pawn))
        | (pawn_attacks(Color::White, sq) & board.pieces(Color::Black, PieceKind::Pawn))
        | (knight_attacks(sq) & board.kind(PieceKind::Knight))
        | (king_attacks(sq) & board.kind(PieceKind::King))
        | (bishop_attacks(sq, occupied) & (board.kind(PieceKind::Bishop) | queens))
        | (rook_attacks(sq, occupied) & (board.kind(PieceKind::Rook) | queens))
}

/// The least valuable piece of `side` among `attackers`.
fn cheapest(board: &Board, attackers: Bitboard, side: Color) -> Option<(PieceKind, Square)> {
    let own = attackers & board.color(side);
    if own.is_empty() {
        return None;
    }
    PieceKind::ALL
        .into_iter()
        .find_map(|kind| (own & board.kind(kind)).lsb().map(|sq| (kind, sq)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loses(fen: &str, mv: &str) -> bool {
        let board = Board::from_fen(fen).unwrap();
        loses_material(&board, board.parse_move(mv).unwrap())
    }

    #[test]
    fn single_captures() {
        // Queen takes a pawn: free, then protected by another pawn.
        assert!(!loses("4k3/8/8/3p4/8/8/3Q4/4K3 w - - 0 1", "d2d5"));
        assert!(loses("4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1", "d2d5"));
        // Rook takes a protected knight, and a protected rook.
        assert!(loses("4k3/8/4p3/3n4/8/8/3R4/4K3 w - - 0 1", "d2d5"));
        assert!(!loses("4k3/8/4p3/3r4/8/8/3R4/4K3 w - - 0 1", "d2d5"));
        // Bishop for knight is an even swap.
        assert!(!loses("4k3/8/4p3/3n4/8/1B6/8/4K3 w - - 0 1", "b3d5"));
    }

    #[test]
    fn long_exchanges() {
        // Two attackers against one defender wins the pawn, two against
        // two doesn't. The rooks on the d-file work through each other.
        assert!(!loses("3rk3/8/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5"));
        assert!(loses("3rk3/3r4/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5"));
        // With the queen in front she is lost for a pawn and a rook.
        assert!(loses("3rk3/8/8/3p4/8/8/3Q4/3RK3 w - - 0 1", "d2d5"));
        // A bishop behind the pawn joins in after the pawn has taken.
        assert!(!loses("4k3/8/2n5/4p3/3P4/2B2N2/8/4K3 w - - 0 1", "f3e5"));
    }

    #[test]
    fn kings_only_take_what_is_free() {
        assert!(loses("8/8/4k3/3p4/8/8/3R4/4K3 w - - 0 1", "d2d5"));
        assert!(!loses("8/8/4k3/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5"));
    }

    #[test]
    fn en_passant_and_promotions() {
        assert!(!loses("4k3/2p5/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"));
        assert!(!loses("3rk3/2P5/8/8/8/8/8/4K3 w - - 0 1", "c7d8q"));
    }

    #[test]
    fn goals_and_quiet_moves() {
        let gains = |fen: &str, mv: &str, goal| {
            let board = Board::from_fen(fen).unwrap();
            gains(&board, board.parse_move(mv).unwrap(), goal)
        };
        // A rook takes a protected knight: 300 won, 500 lost.
        let fen = "4k3/8/4p3/3n4/8/8/3R4/4K3 w - - 0 1";
        assert!(gains(fen, "d2d5", -200) && !gains(fen, "d2d5", -199));
        // Unprotected it is worth a knight and no more.
        let fen = "4k3/8/8/3n4/8/8/3R4/4K3 w - - 0 1";
        assert!(gains(fen, "d2d5", 300) && !gains(fen, "d2d5", 301));
        // Next to a pawn that can take her the queen is lost for nothing.
        let fen = "4k3/8/4p3/8/8/8/3Q4/4K3 w - - 0 1";
        assert!(gains(fen, "d2d4", 0) && !gains(fen, "d2d5", 0));
        assert!(gains(fen, "d2d5", -900) && !gains(fen, "d2d5", -899));
        // Castling never loses anything.
        let fen = "4k3/8/8/8/8/8/8/4K2R w K - 0 1";
        assert!(gains(fen, "e1g1", 0) && !gains(fen, "e1g1", 1));
    }

    #[test]
    fn both_colors() {
        assert!(loses("4k3/3q4/8/8/3P4/4P3/8/4K3 b - - 0 1", "d7d4"));
        assert!(!loses("4k3/3q4/8/8/3P4/8/8/4K3 b - - 0 1", "d7d4"));
    }

    /// The same question answered slowly by really playing the captures,
    /// ignoring pins and checks just like the real one.
    fn exchange(board: &Board, occupied: Bitboard, to: Square, on_square: i32, side: Color) -> i32 {
        let attackers = attackers_to(board, to, occupied) & occupied;
        let Some((kind, sq)) = cheapest(board, attackers, side) else {
            return 0;
        };
        if kind == PieceKind::King && !(attackers & board.color(side.flip())).is_empty() {
            return 0;
        }
        let mut left = occupied;
        left.clear(sq);
        let reply = exchange(board, left, to, VALUES[kind.index()], side.flip());
        (on_square - reply).max(0)
    }

    #[test]
    fn agrees_with_playing_it_out() {
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "2r2rk1/1bqnbppp/pp1ppn2/8/2PNP3/1PN1BP2/P2QB1PP/2RR2K1 w - - 0 15",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        let mut checked = 0;
        let mut losing = 0;
        for fen in fens {
            let mut boards = vec![Board::from_fen(fen).unwrap()];
            for _ in 0..3 {
                let mut next_boards = Vec::new();
                for board in &boards {
                    for &mv in board.legal_moves().iter() {
                        if mv.is_capture() && mv.promoted_to().is_none() {
                            let mut occupied = board.occupied();
                            occupied.clear(mv.from());
                            let kind = board.piece_on(mv.from()).unwrap().kind;
                            let victim = if mv.is_en_passant() {
                                occupied
                                    .clear(Square::from_coords(mv.to().file(), mv.from().rank()));
                                PieceKind::Pawn
                            } else {
                                board.piece_on(mv.to()).unwrap().kind
                            };
                            let them = board.side_to_move.flip();
                            let reply =
                                exchange(board, occupied, mv.to(), VALUES[kind.index()], them);
                            let expected = VALUES[victim.index()] < reply;
                            assert_eq!(
                                loses_material(board, mv),
                                expected,
                                "{} {mv}",
                                board.to_fen()
                            );
                            checked += 1;
                            losing += expected as u32;
                        }
                        let mut next = board.clone();
                        next.make_move(mv);
                        next_boards.push(next);
                    }
                }
                boards = next_boards;
            }
        }
        assert!(checked > 10_000 && losing > 1_000, "{checked} {losing}");
    }
}
