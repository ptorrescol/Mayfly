//! The network's loops for processors that handle many numbers at once.
//!
//! Each module says what a register of its processors is and how to work
//! with it. `loops!` then writes the same loops for all of them. A function
//! here may only be called if the processor has the features it names.

use std::arch::x86_64::*;

use crate::nnue::{HIDDEN, QA, Row, add_row_plain, switch_rows_plain};

macro_rules! loops {
    ($features:literal) => {
        const _: () = assert!(HIDDEN.is_multiple_of(BLOCK * LANES));

        /// Reads `LANES` numbers. `at` has to be a multiple of that, and
        /// below `HIDDEN`.
        #[target_feature(enable = $features)]
        #[inline]
        unsafe fn load(row: &Row, at: usize) -> Lanes {
            unsafe { row.0.as_ptr().add(at).cast::<Lanes>().read() }
        }

        #[target_feature(enable = $features)]
        #[inline]
        unsafe fn store(row: &mut Row, at: usize, lanes: Lanes) {
            unsafe { row.0.as_mut_ptr().add(at).cast::<Lanes>().write(lanes) }
        }

        #[target_feature(enable = $features)]
        pub unsafe fn switch_rows(
            before: &Row,
            after: &mut Row,
            off: [Option<&Row>; 2],
            on: [Option<&Row>; 2],
        ) {
            switch_rows_plain(before, after, off, on);
        }

        #[target_feature(enable = $features)]
        pub unsafe fn add_row(sums: &mut Row, row: &Row, sign: i16) {
            add_row_plain(sums, row, sign);
        }

        #[target_feature(enable = $features)]
        pub unsafe fn weighted_sum(sums: &Row, weights: &Row) -> i32 {
            let mut totals = [zero(); 4];
            for block in 0..HIDDEN / (4 * LANES) {
                for (i, total) in totals.iter_mut().enumerate() {
                    let at = (4 * block + i) * LANES;
                    let (sum, weight) = unsafe { (load(sums, at), load(weights, at)) };
                    *total = add_product(*total, sum, weight);
                }
            }
            add_lanes(totals)
        }

        /// Writing the result and summing it up in a single pass saves
        /// reading it all back from memory.
        #[target_feature(enable = $features)]
        pub unsafe fn switch_and_sum(
            before: &Row,
            after: &mut Row,
            off: [Option<&Row>; 2],
            on: [Option<&Row>; 2],
            weights: &Row,
        ) -> i32 {
            // A loop for each kind of move, so that none has to ask inside
            // the loop how many rows there are.
            unsafe {
                match (off, on) {
                    ([Some(a), None], [Some(b), None]) => {
                        switch_some(before, after, [a], [b], weights)
                    }
                    ([Some(a), Some(c)], [Some(b), None]) => {
                        switch_some(before, after, [a, c], [b], weights)
                    }
                    ([Some(a), Some(c)], [Some(b), Some(d)]) => {
                        switch_some(before, after, [a, c], [b, d], weights)
                    }
                    _ => switch_some(before, after, [], [], weights),
                }
            }
        }

        #[target_feature(enable = $features)]
        #[inline]
        unsafe fn switch_some<const OFF: usize, const ON: usize>(
            before: &Row,
            after: &mut Row,
            off: [&Row; OFF],
            on: [&Row; ON],
            weights: &Row,
        ) -> i32 {
            let mut totals = [zero(); 4];
            for block in 0..HIDDEN / (4 * LANES) {
                for (i, total) in totals.iter_mut().enumerate() {
                    let at = (4 * block + i) * LANES;
                    let (mut sum, weight) = unsafe { (load(before, at), load(weights, at)) };
                    for row in off {
                        sum = sub(sum, unsafe { load(row, at) });
                    }
                    for row in on {
                        sum = add(sum, unsafe { load(row, at) });
                    }
                    unsafe { store(after, at, sum) };
                    *total = add_product(*total, sum, weight);
                }
            }
            add_lanes(totals)
        }

        /// Goes through the sums in blocks that fit in the processor's
        /// registers. Each block is read once, changed by all the rows, and
        /// written once.
        #[target_feature(enable = $features)]
        pub unsafe fn switch_many_and_sum(
            sums: &mut Row,
            copy: &mut Row,
            off: &[&Row],
            on: &[&Row],
            weights: &Row,
        ) -> i32 {
            let mut totals = [zero(); 4];
            for start in (0..HIDDEN).step_by(BLOCK * LANES) {
                let at = |i: usize| start + i * LANES;
                let mut block = [zero(); BLOCK];
                for (i, sum) in block.iter_mut().enumerate() {
                    *sum = unsafe { load(sums, at(i)) };
                }
                for row in off {
                    for (i, sum) in block.iter_mut().enumerate() {
                        *sum = sub(*sum, unsafe { load(row, at(i)) });
                    }
                }
                for row in on {
                    for (i, sum) in block.iter_mut().enumerate() {
                        *sum = add(*sum, unsafe { load(row, at(i)) });
                    }
                }
                for (i, &sum) in block.iter().enumerate() {
                    unsafe {
                        store(sums, at(i), sum);
                        store(copy, at(i), sum);
                    }
                    let total = &mut totals[i % 4];
                    *total = add_product(*total, sum, unsafe { load(weights, at(i)) });
                }
            }
            add_lanes(totals)
        }
    };
}

/// For nearly every processor since about 2013: 16 numbers at a time.
pub mod avx2 {
    use super::*;

    type Lanes = __m256i;
    const LANES: usize = 16;
    /// How many registers `switch_many_and_sum` fills at once.
    const BLOCK: usize = 8;

    use {_mm256_add_epi16 as add, _mm256_setzero_si256 as zero, _mm256_sub_epi16 as sub};

    /// One step of the weighted sum. `madd` also adds up neighbours, so 8
    /// numbers of 32 bits come out.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn add_product(total: Lanes, sums: Lanes, weights: Lanes) -> Lanes {
        let clipped = _mm256_max_epi16(sums, zero());
        let clipped = _mm256_min_epi16(clipped, _mm256_set1_epi16(QA as i16));
        let product = _mm256_madd_epi16(_mm256_mullo_epi16(clipped, weights), clipped);
        _mm256_add_epi32(total, product)
    }

    /// Adds up everything. There are four totals because the processor can
    /// work on them at the same time, while a single one would have to wait
    /// for each addition.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn add_lanes([a, b, c, d]: [Lanes; 4]) -> i32 {
        let all = _mm256_add_epi32(_mm256_add_epi32(a, b), _mm256_add_epi32(c, d));
        let four = _mm_add_epi32(
            _mm256_castsi256_si128(all),
            _mm256_extracti128_si256::<1>(all),
        );
        let two = _mm_add_epi32(four, _mm_unpackhi_epi64(four, four));
        let one = _mm_add_epi32(two, _mm_shuffle_epi32::<1>(two));
        _mm_cvtsi128_si32(one)
    }

    loops!("avx2");
}

/// For newer processors with AVX-512: 32 numbers at a time, and one
/// instruction that multiplies and adds.
pub mod avx512 {
    use super::*;

    type Lanes = __m512i;
    const LANES: usize = 32;
    const BLOCK: usize = 16;

    use {_mm512_add_epi16 as add, _mm512_setzero_si512 as zero, _mm512_sub_epi16 as sub};

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    #[inline]
    fn add_product(total: Lanes, sums: Lanes, weights: Lanes) -> Lanes {
        let clipped = _mm512_max_epi16(sums, zero());
        let clipped = _mm512_min_epi16(clipped, _mm512_set1_epi16(QA as i16));
        _mm512_dpwssd_epi32(total, _mm512_mullo_epi16(clipped, weights), clipped)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    #[inline]
    fn add_lanes([a, b, c, d]: [Lanes; 4]) -> i32 {
        let all = _mm512_add_epi32(_mm512_add_epi32(a, b), _mm512_add_epi32(c, d));
        _mm512_reduce_add_epi32(all)
    }

    loops!("avx512f,avx512bw,avx512vnni");
}
