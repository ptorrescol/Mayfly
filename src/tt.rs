//! The transposition table: a memory of positions already searched.
//!
//! Different move orders often lead to the same position (a
//! "transposition"). 1.e4 e5 2.Nf3 and 1.Nf3 e5 2.e4 end up in the same
//! place, and without a memory the search would do all the work twice.
//!
//! The table is one big array. A position's hash decides which slot it
//! uses, so looking one up is a single memory access. There are far more
//! positions than slots, so they overwrite each other all the time. The
//! hash is stored too, to tell whose result is in the slot.
//!
//! The evaluation of the position is kept as well. Even when the result
//! can't be used, because a deeper search is needed now, that saves asking
//! the network again.
//!
//! When several threads search together, this table is how they share what
//! they find. They read and write it at the same time without waiting for
//! each other, see `SharedSlot`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::moves::Move;
use crate::search::CERTAIN;

/// Size in megabytes unless the GUI asks for another one. Testers of the
/// CCRL ranking prefer this default, for games of a few minutes.
pub const DEFAULT_MB: usize = 256;
pub const MAX_MB: usize = 4096;

/// What a stored score says about the real one. Alpha-beta stops looking
/// as soon as a move is good enough, so often it only knows a limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Bound {
    #[default]
    Empty,
    /// There is no score yet, only the evaluation.
    None,
    Exact,
    /// The real score is this or higher.
    Lower,
    /// The real score is this or lower.
    Upper,
}

impl Bound {
    fn from_bits(bits: u8) -> Bound {
        match bits {
            1 => Bound::None,
            2 => Bound::Exact,
            3 => Bound::Lower,
            4 => Bound::Upper,
            _ => Bound::Empty,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Slot {
    /// The last 48 bits of the hash. The first 16 are not missed: there
    /// are at least 2^16 slots, so two hashes that differ only there never
    /// share one.
    key: [u16; 3],
    /// `NO_EVAL` if it isn't known.
    eval: i16,
    /// `Move::default()` (a1a1) stands for "no move".
    mv: Move,
    score: i16,
    depth: u8,
    bound: Bound,
    /// Which search wrote this.
    age: u8,
}

const NO_EVAL: i16 = i16::MIN;

/// A slot the way it lies in memory: two numbers of 8 bytes, which the
/// processor always reads and writes whole. The first has the key and the
/// evaluation, the second everything else.
///
/// Another thread may write the same slot between our two numbers, and
/// then they don't belong together. To notice that, the first is stored
/// mixed (XOR) with the second. If they come from different writes, the
/// key that comes out is garbage and doesn't match the position.
#[derive(Default)]
struct SharedSlot([AtomicU64; 2]);

impl SharedSlot {
    fn load(&self) -> Slot {
        let data = self.0[1].load(Relaxed);
        let first = self.0[0].load(Relaxed) ^ data;
        Slot {
            key: short_key(first),
            eval: (first >> 48) as i16,
            mv: Move::from_bits(data as u16),
            score: (data >> 16) as i16,
            depth: (data >> 32) as u8,
            bound: Bound::from_bits((data >> 40) as u8),
            age: (data >> 48) as u8,
        }
    }

    fn store(&self, slot: Slot) {
        let [a, b, c] = slot.key;
        let first =
            a as u64 | (b as u64) << 16 | (c as u64) << 32 | (slot.eval as u16 as u64) << 48;
        let data = slot.mv.to_bits() as u64
            | (slot.score as u16 as u64) << 16
            | (slot.depth as u64) << 32
            | (slot.bound as u64) << 40
            | (slot.age as u64) << 48;
        self.0[0].store(first ^ data, Relaxed);
        self.0[1].store(data, Relaxed);
    }
}

fn short_key(key: u64) -> [u16; 3] {
    [key as u16, (key >> 16) as u16, (key >> 32) as u16]
}

/// What the table knows about a position.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    /// The best move found, worth trying first.
    pub best_move: Option<Move>,
    pub score: i32,
    pub depth: i32,
    pub bound: Bound,
    /// The static evaluation, if the search needed it.
    pub eval: Option<i32>,
}

impl Entry {
    /// The score to return without searching, if this entry settles the
    /// matter for a search `depth` plies deep with this window. It can lie
    /// outside the window, like any score the search returns.
    pub fn cutoff(&self, depth: i32, alpha: i32, beta: i32) -> Option<i32> {
        let settled = match self.bound {
            Bound::Exact => true,
            Bound::Lower => self.score >= beta,
            Bound::Upper => self.score <= alpha,
            Bound::Empty | Bound::None => false,
        };
        (settled && self.depth >= depth).then_some(self.score)
    }

    /// A better guess than `eval` at what the position is worth: the score,
    /// unless it is a limit that `eval` already respects.
    pub fn refine(&self, eval: i32) -> i32 {
        match self.bound {
            Bound::Exact => self.score,
            Bound::Lower => eval.max(self.score),
            Bound::Upper => eval.min(self.score),
            Bound::Empty | Bound::None => eval,
        }
    }
}

fn empty(count: usize) -> Vec<SharedSlot> {
    std::iter::repeat_with(SharedSlot::default)
        .take(count)
        .collect()
}

pub struct TranspositionTable {
    slots: Vec<SharedSlot>,
    age: u8,
}

impl TranspositionTable {
    pub fn new(megabytes: usize) -> TranspositionTable {
        let count = megabytes.clamp(1, MAX_MB) * 1024 * 1024 / size_of::<SharedSlot>();
        TranspositionTable {
            slots: empty(count),
            age: 0,
        }
    }

    /// Forgets everything, for a new game.
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = SharedSlot::default();
        }
        self.age = 0;
    }

    /// Call at the start of every search. What earlier searches found
    /// stays useful, but is the first to be overwritten.
    pub fn new_search(&mut self) {
        self.age = self.age.wrapping_add(1);
    }

    /// Scales the key down to the number of slots, which unlike taking
    /// the remainder needs no slow division.
    fn index(&self, key: u64) -> usize {
        ((key as u128 * self.slots.len() as u128) >> 64) as usize
    }

    /// Tells the processor to fetch the slot of `key` from memory, which
    /// takes as long as hundreds of instructions. It does that on the side,
    /// so asking early means less waiting in `get`.
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let slot: *const SharedSlot = &self.slots[self.index(key)];
            // Safe because it changes nothing and every x86-64 processor
            // can do it.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(slot.cast()) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    /// `ply` is the distance from the root, see `score_to_table`.
    pub fn get(&self, key: u64, ply: i32) -> Option<Entry> {
        let slot = self.slots[self.index(key)].load();
        if slot.key != short_key(key) || slot.bound == Bound::Empty {
            return None;
        }
        Some(Entry {
            best_move: (slot.mv != Move::default()).then_some(slot.mv),
            score: score_from_table(slot.score as i32, ply),
            depth: slot.depth as i32,
            bound: slot.bound,
            eval: (slot.eval != NO_EVAL).then_some(slot.eval as i32),
        })
    }

    /// Remembers only the evaluation of a position, before it is searched.
    /// Often it turns out that it doesn't have to be, and then nothing else
    /// would be stored. Results of a search are worth more, so this only
    /// takes slots without one.
    pub fn put_eval(&self, key: u64, eval: i32) {
        let shared = &self.slots[self.index(key)];
        if matches!(shared.load().bound, Bound::Empty | Bound::None) {
            shared.store(Slot {
                key: short_key(key),
                eval: eval as i16,
                bound: Bound::None,
                ..Slot::default()
            });
        }
    }

    pub fn put(&self, key: u64, ply: i32, entry: Entry) {
        let age = self.age;
        let shared = &self.slots[self.index(key)];
        let slot = shared.load();
        // A deeper result of this search took more work, so it stays.
        if slot.age == age && slot.depth as i32 > entry.depth {
            return;
        }
        // When no move was good enough there is no best one. An older
        // guess is still better than nothing.
        let mv = match entry.best_move {
            Some(mv) => mv,
            None if slot.key == short_key(key) => slot.mv,
            None => Move::default(),
        };
        shared.store(Slot {
            key: short_key(key),
            eval: entry.eval.map_or(NO_EVAL, |eval| eval as i16),
            mv,
            score: score_to_table(entry.score, ply) as i16,
            depth: entry.depth as u8,
            bound: entry.bound,
            age,
        });
    }
}

/// The search scores a mate, and a win in the endgame tables, by its distance from the root, but the same
/// position can come up at another distance. So the table keeps the
/// distance from the position itself.
fn score_to_table(score: i32, ply: i32) -> i32 {
    if score >= CERTAIN {
        score + ply
    } else if score <= -CERTAIN {
        score - ply
    } else {
        score
    }
}

fn score_from_table(score: i32, ply: i32) -> i32 {
    if score >= CERTAIN {
        score - ply
    } else if score <= -CERTAIN {
        score + ply
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::MATE;
    use crate::types::Square;

    fn entry(score: i32, depth: i32, bound: Bound) -> Entry {
        Entry {
            best_move: None,
            score,
            depth,
            bound,
            eval: None,
        }
    }

    fn some_move() -> Move {
        Move::new(
            Square::parse("e2").unwrap(),
            Square::parse("e4").unwrap(),
            Move::DOUBLE_PUSH,
        )
    }

    #[test]
    fn slots_are_small() {
        assert_eq!(size_of::<SharedSlot>(), 16);
    }

    #[test]
    fn notices_mixed_up_writes() {
        let tt = TranspositionTable::new(1);
        tt.put(42, 0, entry(5, 1, Bound::Exact));
        // As if another thread had written its second number after ours.
        tt.slots[tt.index(42)].0[1].fetch_xor(1 << 20, Relaxed);
        assert!(tt.get(42, 0).is_none());
    }

    #[test]
    fn remembers() {
        let mut tt = TranspositionTable::new(1);
        assert!(tt.get(0, 0).is_none());
        let mv = Some(some_move());
        tt.put(
            42,
            3,
            Entry {
                best_move: mv,
                ..entry(-120, 5, Bound::Lower)
            },
        );
        let found = tt.get(42, 7).unwrap();
        assert_eq!((found.best_move, found.score, found.depth), (mv, -120, 5));
        assert_eq!(found.bound, Bound::Lower);
        // Same slot, other position.
        assert!(tt.get(43, 3).is_none());
        tt.clear();
        assert!(tt.get(42, 3).is_none());
    }

    #[test]
    fn remembers_the_evaluation() {
        let tt = TranspositionTable::new(1);
        for eval in [None, Some(0), Some(-321), Some(10_000)] {
            tt.put(
                7,
                0,
                Entry {
                    eval,
                    ..entry(5, 1, Bound::Upper)
                },
            );
            assert_eq!(tt.get(7, 0).unwrap().eval, eval);
        }
    }

    #[test]
    fn an_evaluation_alone_only_takes_empty_slots() {
        let tt = TranspositionTable::new(1);
        tt.put_eval(7, -40);
        let found = tt.get(7, 0).unwrap();
        assert_eq!((found.eval, found.best_move), (Some(-40), None));
        assert_eq!(found.cutoff(0, -100, 100), None);
        assert_eq!(found.refine(12), 12);
        // Another position in the same slot, then a real result.
        tt.put_eval(8, 60);
        assert!(tt.get(7, 0).is_none());
        tt.put(8, 0, entry(5, 1, Bound::Upper));
        tt.put_eval(7, -40);
        assert_eq!(tt.get(8, 0).unwrap().score, 5);
    }

    /// The table stores only part of the hash. The slot has to give away
    /// the rest, even in the smallest table.
    #[test]
    fn tells_all_hashes_apart() {
        let tt = TranspositionTable::new(1);
        let key = 0x1234_5678_9abc_def0;
        tt.put(key, 0, entry(5, 1, Bound::Exact));
        for bit in 0..64 {
            assert!(tt.get(key ^ 1 << bit, 0).is_none(), "bit {bit}");
        }
    }

    #[test]
    fn mates_count_from_the_position() {
        let tt = TranspositionTable::new(1);
        // Mate 5 plies from the root is 2 plies from a position at ply 3,
        // and so 9 from the root if that position comes up at ply 7.
        tt.put(1, 3, entry(MATE - 5, 4, Bound::Exact));
        assert_eq!(tt.get(1, 7).unwrap().score, MATE - 9);
        tt.put(1, 3, entry(-MATE + 5, 4, Bound::Exact));
        assert_eq!(tt.get(1, 7).unwrap().score, -MATE + 9);
    }

    #[test]
    fn deeper_results_stay_until_the_next_search() {
        let mut tt = TranspositionTable::new(1);
        tt.put(1, 0, entry(10, 6, Bound::Exact));
        tt.put(2, 0, entry(20, 3, Bound::Exact));
        assert!(tt.get(1, 0).is_some());
        tt.new_search();
        tt.put(2, 0, entry(20, 3, Bound::Exact));
        assert!(tt.get(1, 0).is_none());
        assert_eq!(tt.get(2, 0).unwrap().score, 20);
    }

    #[test]
    fn keeps_the_old_move_when_there_is_no_new_one() {
        let tt = TranspositionTable::new(1);
        tt.put(
            1,
            0,
            Entry {
                best_move: Some(some_move()),
                ..entry(10, 2, Bound::Exact)
            },
        );
        tt.put(1, 0, entry(5, 3, Bound::Upper));
        assert_eq!(tt.get(1, 0).unwrap().best_move, Some(some_move()));
    }

    #[test]
    fn cutoffs() {
        // Not deep enough.
        assert_eq!(entry(50, 3, Bound::Exact).cutoff(4, 0, 100), None);
        assert_eq!(entry(50, 4, Bound::Exact).cutoff(4, 0, 100), Some(50));
        assert_eq!(entry(150, 4, Bound::Exact).cutoff(4, 0, 100), Some(150));
        assert_eq!(entry(150, 4, Bound::Lower).cutoff(4, 0, 100), Some(150));
        assert_eq!(entry(-50, 4, Bound::Upper).cutoff(4, 0, 100), Some(-50));
        // A limit inside the window doesn't say which side of it.
        assert_eq!(entry(50, 4, Bound::Lower).cutoff(4, 0, 100), None);
        assert_eq!(entry(50, 4, Bound::Upper).cutoff(4, 0, 100), None);
    }

    #[test]
    fn refines_the_evaluation() {
        assert_eq!(entry(50, 1, Bound::Exact).refine(80), 50);
        assert_eq!(entry(50, 1, Bound::Lower).refine(80), 80);
        assert_eq!(entry(50, 1, Bound::Lower).refine(20), 50);
        assert_eq!(entry(50, 1, Bound::Upper).refine(80), 50);
        assert_eq!(entry(50, 1, Bound::Upper).refine(20), 20);
    }
}
