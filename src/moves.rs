//! Moves, packed into 16 bits, and a fixed-size list to hold them.
//!
//! Layout: bits 0-5 from square, bits 6-11 to square, bits 12-15 a flag
//! saying what kind of move it is. Keeping moves this small matters
//! later, when the search stores millions of them.

use std::fmt;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
use std::slice;

use crate::types::{PieceKind, Square};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Move(u16);

impl Move {
    // Flag values. Bit 2 (value 4) marks captures and bit 3 (value 8)
    // marks promotions, so both checks are a single AND. The low two
    // bits of a promotion say which piece: knight, bishop, rook, queen.
    pub const QUIET: u16 = 0;
    pub const DOUBLE_PUSH: u16 = 1;
    pub const KING_CASTLE: u16 = 2;
    pub const QUEEN_CASTLE: u16 = 3;
    pub const CAPTURE: u16 = 4;
    pub const EN_PASSANT: u16 = 5;
    pub const PROMOTION: u16 = 8;
    pub const PROMOTION_CAPTURE: u16 = 12;

    pub const fn new(from: Square, to: Square, flag: u16) -> Move {
        Move(from.index() as u16 | (to.index() as u16) << 6 | flag << 12)
    }

    /// A promotion to `kind` (knight, bishop, rook or queen).
    pub fn promotion(from: Square, to: Square, kind: PieceKind, capture: bool) -> Move {
        let base = if capture {
            Self::PROMOTION_CAPTURE
        } else {
            Self::PROMOTION
        };
        let piece = kind.index() as u16 - PieceKind::Knight.index() as u16;
        Move::new(from, to, base | piece)
    }

    /// The number that stands for this move.
    pub const fn bits(self) -> u16 {
        self.0
    }

    pub const fn from(self) -> Square {
        Square::new((self.0 & 0x3F) as u8)
    }

    pub const fn to(self) -> Square {
        Square::new(((self.0 >> 6) & 0x3F) as u8)
    }

    pub const fn flag(self) -> u16 {
        self.0 >> 12
    }

    pub const fn is_capture(self) -> bool {
        self.flag() & 4 != 0
    }

    pub const fn is_en_passant(self) -> bool {
        self.flag() == Self::EN_PASSANT
    }

    pub const fn is_double_push(self) -> bool {
        self.flag() == Self::DOUBLE_PUSH
    }

    pub const fn is_castle(self) -> bool {
        matches!(self.flag(), Self::KING_CASTLE | Self::QUEEN_CASTLE)
    }

    /// The piece a pawn turns into, if this is a promotion.
    pub fn promoted_to(self) -> Option<PieceKind> {
        if self.flag() & 8 == 0 {
            return None;
        }
        Some(match self.flag() & 3 {
            0 => PieceKind::Knight,
            1 => PieceKind::Bishop,
            2 => PieceKind::Rook,
            _ => PieceKind::Queen,
        })
    }
}

/// UCI notation: from square, to square, and a promotion letter if any,
/// e.g. "e2e4", "e1g1" (castling) or "a7a8q".
impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}{}", self.from(), self.to())?;
        if let Some(kind) = self.promoted_to() {
            let c = match kind {
                PieceKind::Knight => 'n',
                PieceKind::Bishop => 'b',
                PieceKind::Rook => 'r',
                _ => 'q',
            };
            write!(f, "{c}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self}")
    }
}

/// No legal chess position has more than 218 moves, so a fixed array on
/// the stack is enough, and avoids allocating for every position.
pub const MAX_MOVES: usize = 256;

/// The legal moves of a position, or some of them.
pub type MoveList = List<Move>;

/// A list with room for one item per move.
///
/// The search makes a few of these for every position. Filling the unused
/// places with zeros first would take time for nothing, so they are left as
/// they are, and only the first `len` may be read.
#[derive(Clone)]
pub struct List<T: Copy> {
    items: [MaybeUninit<T>; MAX_MOVES],
    len: usize,
}

impl<T: Copy> List<T> {
    pub fn new() -> List<T> {
        List {
            items: [const { MaybeUninit::uninit() }; MAX_MOVES],
            len: 0,
        }
    }

    pub fn push(&mut self, item: T) {
        self.items[self.len].write(item);
        self.len += 1;
    }

    /// Adds the first `count` items of `many`, which holds more than one,
    /// such as a register.
    ///
    /// # Safety
    /// `many` has to be made of at least `count` items of type `T`.
    #[inline(always)]
    pub unsafe fn push_many<V>(&mut self, many: V, count: usize) {
        debug_assert!(count <= size_of::<V>() / size_of::<T>());
        assert!(self.len + size_of::<V>() / size_of::<T>() <= MAX_MOVES);
        unsafe {
            self.items
                .as_mut_ptr()
                .add(self.len)
                .cast::<V>()
                .write_unaligned(many)
        };
        self.len += count;
    }

    /// Keeps only the first `len` items.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// Keeps only the items for which `keep` returns true.
    pub fn retain(&mut self, mut keep: impl FnMut(T) -> bool) {
        let mut kept = 0;
        for i in 0..self.len {
            let item = self[i];
            if keep(item) {
                self[kept] = item;
                kept += 1;
            }
        }
        self.len = kept;
    }
}

impl<T: Copy> Default for List<T> {
    fn default() -> Self {
        List::new()
    }
}

impl<T: Copy> Deref for List<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // Safe because `push` has filled the first `len` places.
        unsafe { slice::from_raw_parts(self.items.as_ptr().cast(), self.len) }
    }
}

/// Lets the search reorder the moves in place, e.g. with `sort_by_key`.
impl<T: Copy> DerefMut for List<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // Safe for the same reason.
        unsafe { slice::from_raw_parts_mut(self.items.as_mut_ptr().cast(), self.len) }
    }
}

impl<'a, T: Copy> IntoIterator for &'a List<T> {
    type Item = &'a T;
    type IntoIter = slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sq(s: &str) -> Square {
        Square::parse(s).unwrap()
    }

    #[test]
    fn packs_and_unpacks() {
        let mv = Move::new(sq("e2"), sq("e4"), Move::DOUBLE_PUSH);
        assert_eq!(mv.from(), sq("e2"));
        assert_eq!(mv.to(), sq("e4"));
        assert!(mv.is_double_push());
        assert!(!mv.is_capture());
        assert_eq!(mv.to_string(), "e2e4");
    }

    #[test]
    fn promotions() {
        for (kind, text) in [
            (PieceKind::Knight, "b7a8n"),
            (PieceKind::Bishop, "b7a8b"),
            (PieceKind::Rook, "b7a8r"),
            (PieceKind::Queen, "b7a8q"),
        ] {
            let mv = Move::promotion(sq("b7"), sq("a8"), kind, true);
            assert_eq!(mv.promoted_to(), Some(kind));
            assert!(mv.is_capture());
            assert_eq!(mv.to_string(), text);
        }
        let quiet = Move::promotion(sq("e7"), sq("e8"), PieceKind::Queen, false);
        assert!(!quiet.is_capture());
    }

    #[test]
    fn flags() {
        assert!(Move::new(sq("e5"), sq("d6"), Move::EN_PASSANT).is_capture());
        assert!(Move::new(sq("e5"), sq("d6"), Move::EN_PASSANT).is_en_passant());
        assert!(Move::new(sq("e1"), sq("g1"), Move::KING_CASTLE).is_castle());
        assert!(Move::new(sq("e1"), sq("c1"), Move::QUEEN_CASTLE).is_castle());
        assert_eq!(
            Move::new(sq("e1"), sq("g1"), Move::KING_CASTLE).promoted_to(),
            None
        );
    }

    #[test]
    fn list_retain() {
        let mut list = MoveList::new();
        for i in 0..10 {
            list.push(Move::new(Square::new(i), Square::new(i + 8), Move::QUIET));
        }
        list.retain(|m| m.from().index() % 2 == 0);
        assert_eq!(list.len(), 5);
        assert!(list.iter().all(|m| m.from().index() % 2 == 0));
    }
}
