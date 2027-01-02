//! The start of the released program. It holds the whole engine twice, see
//! `build-release.sh`, and runs the copy that suits the processor.

fn main() {
    // What the compiler calls x86-64-v3.
    let newer = is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("lzcnt")
        && is_x86_feature_detected!("movbe");
    if newer {
        newer::uci::run();
    } else {
        older::uci::run();
    }
}
