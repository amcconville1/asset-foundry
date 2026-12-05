//! Deterministic cross-platform PRNG (`SplitMix64`) for seeded part builders.

/// Deterministic 64-bit SplitMix64 PRNG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

/// Deterministic per-part seed matching Python `seed * 1_000_003 + zlib.crc32(part_id.encode())`.
pub fn part_seed(seed: i64, part_id: &str) -> i64 {
    seed.wrapping_mul(1_000_003)
        .wrapping_add(crc32fast::hash(part_id.as_bytes()) as i64)
}

impl SplitMix64 {
    /// Construct from a raw 64-bit seed.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Seed from recipe `seed` and `part_id` using `seed * 1_000_003 + crc32(part_id)`.
    pub fn for_part(seed: i64, part_id: &str) -> Self {
        Self::new(part_seed(seed, part_id) as u64)
    }

    /// Advance and return the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform `f64` in `[lo, hi)`.
    #[inline]
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

#[cfg(test)]
mod tests {
    use super::SplitMix64;

    #[test]
    fn deterministic_for_same_seed_and_part_id() {
        let mut a = SplitMix64::for_part(42, "wall_north");
        let mut b = SplitMix64::for_part(42, "wall_north");
        let mut c = SplitMix64::for_part(42, "wall_south");
        let seq_a: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
        let seq_c: Vec<u64> = (0..8).map(|_| c.next_u64()).collect();
        assert_eq!(seq_a, seq_b);
        assert_ne!(seq_a, seq_c);
    }

    #[test]
    fn next_f64_in_unit_interval() {
        let mut rng = SplitMix64::for_part(0, "blob");
        for _ in 0..1000 {
            let v = rng.next_f64();
            assert!((0.0..1.0).contains(&v));
        }
    }
}
