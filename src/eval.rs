//! Handwritten evaluation: how good a position looks without searching.
//!
//! The search uses a neural network for this (see `nnue`), and these rules
//! only when a side has nothing but its king left. They are also what the
//! `eval` command explains, as the network can't say why it likes a position.
//!
//! The base is what every piece is worth on its square, early in the game
//! and late (see `psqt`). Those sums are blended by how much is left on the
//! board.
//!
//! Then there is the pawn structure (see `pawns`), how freely the pieces
//! can move (see `mobility`), how safe the kings are (see `king`), a few
//! bonuses for pieces that work well with what is around them, and a
//! "mop-up" bonus for mating a lone king. A mate with king and rook can be
//! sixteen moves away, much further than the search sees, and until then
//! every position is just "a rook up". The bonus makes the steps on the way
//! there count as progress.
//!
//! Scores are in centipawns (100 = one pawn). `evaluate` returns the score
//! from the point of view of the side to move: positive means the side to
//! move is better. That is what a negamax search wants.

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::king::pawn_cover;
use crate::mobility::mobility;
use crate::pawns::pawn_structure;
use crate::psqt::{MAX_PHASE, Score, material, piece_score};
use crate::types::{Color, Piece, PieceKind, Square};

/// Rough piece values for deciding which captures to try first, indexed
/// by `PieceKind::index()`. The evaluation has its own, see `psqt`.
pub const PIECE_VALUES: [i32; 6] = [100, 320, 330, 500, 900, 0];

/// For having both bishops. Each can only ever reach half the squares, but
/// together they cover the whole board.
const BISHOP_PAIR: Score = Score::new(28, 53);

/// For every rook on a file without any pawns, where nothing is in its way.
const ROOK_OPEN_FILE: Score = Score::new(35, 0);

/// For every rook on a file with only enemy pawns: it isn't blocked by its
/// own, and has something to attack.
const ROOK_HALF_OPEN_FILE: Score = Score::new(12, 22);

/// The bishop pair and rooks on open files.
fn piece_bonuses(board: &Board, color: Color) -> Score {
    let mut score = Score::ZERO;
    // Two bishops on the same color of squares would need a promotion, so
    // counting them is enough.
    if board.pieces(color, PieceKind::Bishop).count() >= 2 {
        score += BISHOP_PAIR;
    }
    let pawns = board.kind(PieceKind::Pawn);
    let ours = board.pieces(color, PieceKind::Pawn);
    for rook in board.pieces(color, PieceKind::Rook) {
        let file = Bitboard::file(rook.file());
        if (file & pawns).is_empty() {
            score += ROOK_OPEN_FILE;
        } else if (file & ours).is_empty() {
            score += ROOK_HALF_OPEN_FILE;
        }
    }
    score
}

/// Mop-up points for each step the lone king is away from the centre.
const MOP_UP_EDGE: i32 = 10;

/// Mop-up points for each step closer together the two kings are.
const MOP_UP_KINGS: i32 = 20;

/// The same for each step closer to a corner the bishop can attack, which
/// is where a bishop and a knight have to mate.
const MOP_UP_CORNER: i32 = 30;

/// The bonus for `color` when the opponent has only the king left and
/// `color` still has enough to mate: drive that king to the edge, best of
/// all into a corner, and bring our own king closer, because the pieces
/// can't mate without its help.
fn mop_up(board: &Board, color: Color) -> i32 {
    let them = color.flip();
    if board.color(them).count() > 1 {
        return 0;
    }
    let ours = board.king_square(color);
    let theirs = board.king_square(them);
    let closer = MOP_UP_KINGS * (14 - distance(ours, theirs));
    let count = |kind| board.pieces(color, kind).count();
    if count(PieceKind::Rook) + count(PieceKind::Queen) > 0 || count(PieceKind::Bishop) > 1 {
        MOP_UP_EDGE * centre_distance(theirs) + closer
    } else if count(PieceKind::Bishop) == 1 && count(PieceKind::Knight) > 0 {
        let bishop = board.pieces(color, PieceKind::Bishop).lsb().unwrap();
        let to_corner = if is_light(bishop) {
            // a8 or h1.
            corner_distance(theirs, 0, 7).min(corner_distance(theirs, 7, 0))
        } else {
            corner_distance(theirs, 0, 0).min(corner_distance(theirs, 7, 7))
        };
        MOP_UP_CORNER * (7 - to_corner) + closer
    } else {
        0
    }
}

fn is_light(sq: Square) -> bool {
    (sq.file() + sq.rank()) % 2 == 1
}

/// King moves from `sq` to a corner.
fn corner_distance(sq: Square, file: u8, rank: u8) -> i32 {
    sq.file().abs_diff(file).max(sq.rank().abs_diff(rank)) as i32
}

/// Whether `color`, facing a lone king, can't win however far ahead it is:
/// a single bishop or knight can't mate, and neither can two knights if the
/// other side defends. Nor does a bishop help a pawn on the edge if it
/// can't attack the corner where that promotes, once the king is there.
fn cannot_win(board: &Board, color: Color) -> bool {
    let count = |kind| board.pieces(color, kind).count();
    if count(PieceKind::Rook) + count(PieceKind::Queen) > 0 {
        return false;
    }
    let (knights, bishops) = (count(PieceKind::Knight), count(PieceKind::Bishop));
    let pawns = board.pieces(color, PieceKind::Pawn);
    if pawns.is_empty() {
        return knights + bishops <= 1 || (bishops == 0 && knights == 2);
    }
    let edge = [0, 7]
        .into_iter()
        .find(|&f| (pawns & !Bitboard::file(f)).is_empty());
    let Some(file) = edge else { return false };
    let corner = Square::from_coords(file, if color == Color::White { 7 } else { 0 });
    let helps = |bishop| is_light(bishop) == is_light(corner);
    let theirs = board.king_square(color.flip());
    knights == 0
        && !board
            .pieces(color, PieceKind::Bishop)
            .into_iter()
            .any(helps)
        && corner_distance(theirs, corner.file(), corner.rank()) <= 1
}

/// Steps along ranks and files from the nearest of the four centre
/// squares: 0 on those, 6 in a corner.
fn centre_distance(sq: Square) -> i32 {
    let from_middle = |x: u8| (3 - x as i32).max(x as i32 - 4);
    from_middle(sq.file()) + from_middle(sq.rank())
}

/// Steps along ranks and files between two squares, at most 14.
fn distance(a: Square, b: Square) -> i32 {
    (a.file().abs_diff(b.file()) + a.rank().abs_diff(b.rank())) as i32
}

/// The phase used for blending: `MAX_PHASE` is all middlegame, 0 is all
/// endgame.
fn phase(board: &Board) -> i32 {
    board.phase().min(MAX_PHASE)
}

/// The score of the position from the side to move's point of view.
pub fn evaluate(board: &Board) -> i32 {
    for color in Color::ALL {
        // The other side can't win either, so it's a draw.
        if board.color(color.flip()).count() == 1 && cannot_win(board, color) {
            return 0;
        }
    }
    let pawns = pawn_structure(board, Color::White) - pawn_structure(board, Color::Black);
    let moves = mobility(board, Color::White) - mobility(board, Color::Black);
    let kings = pawn_cover(board, Color::White) - pawn_cover(board, Color::Black);
    let bonuses = piece_bonuses(board, Color::White) - piece_bonuses(board, Color::Black);
    let score = (board.piece_scores() + pawns + moves + kings + bonuses).taper(phase(board))
        + mop_up(board, Color::White)
        - mop_up(board, Color::Black);
    match board.side_to_move {
        Color::White => score,
        Color::Black => -score,
    }
}

/// The parts of the evaluation, kept apart so the `eval` command can show
/// where the score comes from. Index 0 is white, 1 is black, and both are
/// from their own point of view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvalParts {
    pub material: [Score; 2],
    pub squares: [Score; 2],
    pub pawns: [Score; 2],
    pub mobility: [Score; 2],
    pub pawn_cover: [Score; 2],
    pub bonuses: [Score; 2],
    pub mop_up: [i32; 2],
    pub phase: i32,
}

/// Works out every part on its own. Slower than `evaluate`, but for showing
/// them that doesn't matter.
pub fn eval_parts(board: &Board) -> EvalParts {
    let mut parts = EvalParts {
        phase: phase(board),
        ..EvalParts::default()
    };
    for color in Color::ALL {
        let side = color.index();
        for kind in PieceKind::ALL {
            for sq in board.pieces(color, kind) {
                let score = piece_score(Piece::new(color, kind), sq);
                let score = if color == Color::White { score } else { -score };
                parts.material[side] += material(kind);
                parts.squares[side] += score - material(kind);
            }
        }
        parts.pawns[side] = pawn_structure(board, color);
        parts.mobility[side] = mobility(board, color);
        parts.pawn_cover[side] = pawn_cover(board, color);
        parts.bonuses[side] = piece_bonuses(board, color);
        parts.mop_up[side] = mop_up(board, color);
    }
    parts
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::types::Piece;

    fn eval_fen(fen: &str) -> i32 {
        evaluate(&Board::from_fen(fen).unwrap())
    }

    /// The same position with colors swapped: every piece moves to the
    /// mirrored square (e2 -> e7) and changes color, and the other side
    /// is to move. Castling and en passant don't matter for the eval.
    pub fn color_flip(board: &Board) -> Board {
        let mut flipped = Board::empty();
        for i in 0..64 {
            let sq = Square::new(i);
            if let Some(p) = board.piece_on(sq) {
                let mirrored = Square::new(i ^ 56);
                flipped.put(mirrored, Piece::new(p.color.flip(), p.kind));
            }
        }
        flipped.side_to_move = board.side_to_move.flip();
        flipped
    }

    #[test]
    fn draws_against_a_lone_king() {
        let score = |fen: &str| evaluate(&Board::from_fen(fen).unwrap());
        // One minor piece, and two knights.
        assert_eq!(score("8/8/4k3/8/8/2B5/8/4K3 w - - 0 1"), 0);
        assert_eq!(score("8/8/4k3/8/8/2N5/8/4K3 b - - 0 1"), 0);
        assert_eq!(score("8/8/4k3/8/8/2NN4/8/4K3 w - - 0 1"), 0);
        // Two bishops, and a bishop and a knight, do win.
        assert!(score("8/8/4k3/8/8/2BB4/8/4K3 w - - 0 1") > 300);
        assert!(score("8/8/4k3/8/8/2BN4/8/4K3 w - - 0 1") > 300);
        // A dark-squared bishop can't help a pawn to a8, unless the king is
        // too far away to stop it.
        assert_eq!(score("1k6/8/8/P7/8/2B5/8/4K3 w - - 0 1"), 0);
        assert!(score("8/8/8/P7/8/2B2k2/8/4K3 w - - 0 1") > 100);
        assert!(score("1k6/8/8/P7/8/3B4/8/4K3 w - - 0 1") > 100);
        assert_eq!(score("4k3/8/8/2b5/7p/8/6K1/8 b - - 0 1"), 0);
    }

    #[test]
    fn bishop_and_knight_mate_in_the_right_corner() {
        let score = |fen: &str| evaluate(&Board::from_fen(fen).unwrap());
        // The bishop is on dark squares, and so are a1 and h8.
        let right = score("7k/8/5K2/8/8/2B5/3N4/8 w - - 0 1");
        let wrong = score("k7/8/2K5/8/8/2B5/3N4/8 w - - 0 1");
        assert!(right > wrong + 100, "{right} {wrong}");
    }

    #[test]
    fn startpos_is_zero() {
        let b = Board::startpos();
        assert_eq!(evaluate(&b), 0);
        let mut black_to_move = b.clone();
        black_to_move.side_to_move = Color::Black;
        assert_eq!(evaluate(&black_to_move), 0);
    }

    #[test]
    fn symmetric_positions_are_zero() {
        let fens = [
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 4 4",
            "r4rk1/ppp2ppp/2nb1n2/3qp3/3QP3/2NB1N2/PPP2PPP/R4RK1 b - - 0 1",
            "8/pp3kpp/8/8/8/8/PP3KPP/8 w - - 0 1",
        ];
        for fen in fens {
            assert_eq!(eval_fen(fen), 0, "{fen}");
        }
    }

    #[test]
    fn queen_up_is_clearly_positive() {
        // Start position without black's queen.
        let white_to_move = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        assert!(eval_fen(white_to_move) > 800);
        // Same position, black to move: black is a queen down.
        let black_to_move = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1";
        assert!(eval_fen(black_to_move) < -800);
    }

    #[test]
    fn color_flip_gives_same_score() {
        // Lopsided positions where the two sides are not mirror images.
        let fens = [
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "4k3/8/8/3q4/8/8/2N5/4K3 b - - 0 1",
            "8/8/2k5/8/4K3/8/8/7R w - - 0 1",
        ];
        for fen in fens {
            let b = Board::from_fen(fen).unwrap();
            assert_eq!(evaluate(&b), evaluate(&color_flip(&b)), "{fen}");
        }
    }

    #[test]
    fn piece_square_tables_point_the_right_way() {
        // Knight on the rim is worse than in the centre.
        let rim = "4k3/4p3/8/8/N7/8/4P3/4K3 w - - 0 1";
        let centre = "4k3/4p3/8/8/3N4/8/4P3/4K3 w - - 0 1";
        assert!(eval_fen(centre) > eval_fen(rim));
        // An advanced pawn is worth more than one at home.
        let home = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1";
        let advanced = "4k3/4P3/8/8/8/8/8/4K3 w - - 0 1";
        assert!(eval_fen(advanced) > eval_fen(home));
        // Same pawn read from black's side: e7 for black matches e2 for white.
        let black_home = "4k3/4p3/8/8/8/8/8/4K3 b - - 0 1";
        assert_eq!(eval_fen(black_home), eval_fen(home));
    }

    #[test]
    fn king_belongs_in_the_centre_only_late() {
        // Everything on the board: castled is better than e4.
        let castled = "rnbq1rk1/pppppppp/5n2/2b5/2B5/5N2/PPPPPPPP/RNBQ1RK1 w - - 0 1";
        let central = "rnbq1rk1/pppppppp/5n2/2b5/2B1K3/5N2/PPPPPPPP/RNBQ1R2 w - - 0 1";
        assert!(eval_fen(castled) > eval_fen(central));
        // Kings and pawns only: the other way round.
        let corner = "4k3/pppp4/8/8/8/8/PPPP4/7K w - - 0 1";
        let central = "4k3/pppp4/8/8/3K4/8/PPPP4/8 w - - 0 1";
        assert!(eval_fen(central) > eval_fen(corner));
    }

    #[test]
    fn phase_follows_the_pieces() {
        let phase = |fen: &str| phase(&Board::from_fen(fen).unwrap());
        assert_eq!(
            phase("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
            MAX_PHASE
        );
        assert_eq!(phase("4k3/pppp4/8/8/8/8/PPPP4/4K3 w - - 0 1"), 0);
        assert_eq!(phase("3qk3/8/8/8/8/8/8/2RQK1N1 w - - 0 1"), 4 + 4 + 2 + 1);
        // Two extra queens don't make it more than a middlegame.
        assert_eq!(
            phase("rnbqkbnr/8/8/8/8/8/8/RNBQKBNR w KQkq - 0 1"),
            MAX_PHASE
        );
        assert_eq!(
            phase("rnbqkbnr/8/8/8/8/8/QQ6/RNBQKBNR w KQkq - 0 1"),
            MAX_PHASE
        );
    }

    #[test]
    fn running_totals_match_a_fresh_count() {
        // Castling, captures, en passant and a promotion on the way.
        let line = "e2e4 g8f6 e4e5 d7d5 e5d6 g7g6 d6c7 f8g7 g1f3 e8g8 c7b8q a8b8 f1e2 b8a8 e1g1";
        let mut board = Board::startpos();
        for text in line.split_whitespace() {
            board.make_move(board.parse_move(text).unwrap());
            let fresh = Board::from_fen(&board.to_fen()).unwrap();
            assert_eq!(board.piece_scores(), fresh.piece_scores(), "after {text}");
            assert_eq!(board.phase(), fresh.phase(), "after {text}");
            // And `eval_parts` adds up to the same.
            let parts = eval_parts(&board);
            let total = |side: usize| parts.material[side] + parts.squares[side];
            assert_eq!(total(0) - total(1), board.piece_scores(), "after {text}");
        }
    }

    #[test]
    fn bishop_pair() {
        let bonus = |fen: &str| piece_bonuses(&Board::from_fen(fen).unwrap(), Color::White);
        assert_eq!(bonus("2b1kb2/8/8/8/8/8/8/2B1KB2 w - - 0 1"), BISHOP_PAIR);
        assert_eq!(bonus("2b1kb2/8/8/8/8/8/8/2B1KN2 w - - 0 1"), Score::ZERO);
    }

    #[test]
    fn rooks_on_open_files() {
        // White's rook is on a file with no pawns at all, then with only a
        // black one, then with only a white one, and then with both.
        let bonus = |fen: &str| piece_bonuses(&Board::from_fen(fen).unwrap(), Color::White);
        assert_eq!(bonus("4k3/1p6/8/8/8/8/1P6/R3K3 w - - 0 1"), ROOK_OPEN_FILE);
        assert_eq!(
            bonus("4k3/p7/8/8/8/8/1P6/R3K3 w - - 0 1"),
            ROOK_HALF_OPEN_FILE
        );
        assert_eq!(bonus("4k3/1p6/8/8/8/8/P7/R3K3 w - - 0 1"), Score::ZERO);
        assert_eq!(bonus("4k3/p7/8/8/8/8/P7/R3K3 w - - 0 1"), Score::ZERO);
        // Every rook counts.
        assert_eq!(bonus("4k3/8/8/8/8/8/8/R3K2R w - - 0 1"), ROOK_OPEN_FILE * 2);
    }

    #[test]
    fn mop_up_rewards_progress() {
        // The lone king is pushed back, always five steps from ours.
        let centre = eval_fen("8/8/4k3/8/1K6/8/8/7R w - - 0 1");
        let edge = eval_fen("2k5/8/8/8/1K6/8/8/7R w - - 0 1");
        let corner = eval_fen("k7/8/8/8/1K6/8/8/7R w - - 0 1");
        assert!(centre < edge && edge < corner);

        // Our king comes closer. Both squares are equally good in the
        // king table, so the difference is all mop-up.
        let far = eval_fen("k7/8/8/8/4K3/8/8/7R w - - 0 1");
        let near = eval_fen("k7/8/8/3K4/8/8/8/7R w - - 0 1");
        assert!(far < near);
    }

    #[test]
    fn mop_up_only_against_a_lone_king() {
        let bonus = |fen: &str| eval_parts(&Board::from_fen(fen).unwrap()).mop_up;
        let [white, black] = bonus("k7/8/8/8/3K4/8/8/7R w - - 0 1");
        assert!(white > 0 && black == 0);
        let [white, black] = bonus("k7/8/8/8/3K4/8/8/7q w - - 0 1");
        assert!(white == 0 && black > 0);
        // The other side still has a pawn, or there is nothing to mate with.
        assert_eq!(bonus("k7/p7/8/8/3K4/8/8/7R w - - 0 1"), [0, 0]);
        assert_eq!(bonus("k7/8/8/8/3K4/8/P7/6B1 w - - 0 1"), [0, 0]);
    }
}
