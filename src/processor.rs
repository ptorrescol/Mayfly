//! What the processor can do.
//!
//! Newer processors have instructions that handle many numbers at once, but
//! a program that uses them doesn't run on older ones. So the few places
//! where they help most exist in several versions, and the program asks
//! here which one to use. All versions give the same results.

use std::sync::LazyLock;

/// From the oldest processors to the newest.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Level {
    /// Nothing special.
    Plain,
    /// 256 bits at a time: nearly every processor since about 2013.
    Avx2,
    /// 512 bits at a time, with all the additions up to Intel's Ice Lake
    /// (2019) and AMD's Zen 4 (2022).
    Avx512,
}

static LEVEL: LazyLock<Level> = LazyLock::new(find);

#[inline]
pub fn level() -> Level {
    *LEVEL
}

fn find() -> Level {
    #[cfg(target_arch = "x86_64")]
    {
        let avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512vbmi")
            && is_x86_feature_detected!("avx512vbmi2")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("popcnt");
        // While counting for a release, both of the newer levels need a run
        // (see .github/build-release.sh).
        let hidden = cfg!(counting) && std::env::var_os("HIDE_AVX512").is_some();
        if avx512 && !hidden {
            return Level::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return Level::Avx2;
        }
    }
    Level::Plain
}
