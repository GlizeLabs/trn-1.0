use rand::Rng;

#[derive(Clone, Debug)]
pub struct SDR {
    pub bits: Vec<u32>,
    pub d: usize,
    pub w: usize,
}

impl SDR {
    #[inline]
    pub fn random(d: usize, w: usize, rng: &mut impl Rng) -> Self {
        let mut indices: Vec<u32> = (0..d as u32).collect();
        let d_u32 = d as u32;
        for i in (1..d_u32).rev() {
            let j = rng.gen_range(0u32..=i);
            indices.swap(i as usize, j as usize);
        }
        indices.truncate(w);
        indices.sort_unstable();
        Self { bits: indices, d, w }
    }

    #[inline]
    pub fn or(&self, other: &SDR) -> SDR {
        let mut out = Vec::with_capacity(self.w + other.w);
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.bits.len() && j < other.bits.len() {
            let (a, b) = (self.bits[i], other.bits[j]);
            if a < b { out.push(a); i += 1; }
            else if a > b { out.push(b); j += 1; }
            else { out.push(a); i += 1; j += 1; }
        }
        out.extend_from_slice(&self.bits[i..]);
        out.extend_from_slice(&other.bits[j..]);
        let w = out.len();
        SDR { bits: out, d: self.d, w }
    }

    #[inline]
    pub fn xor(&self, other: &SDR) -> SDR {
        let mut out = Vec::with_capacity(self.w + other.w);
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.bits.len() && j < other.bits.len() {
            let (a, b) = (self.bits[i], other.bits[j]);
            if a < b { out.push(a); i += 1; }
            else if a > b { out.push(b); j += 1; }
            else { i += 1; j += 1; }
        }
        out.extend_from_slice(&self.bits[i..]);
        out.extend_from_slice(&other.bits[j..]);
        let w = out.len();
        SDR { bits: out, d: self.d, w }
    }

    /// Weighted XOR: preserves target identity while integrating context
    #[inline]
    pub fn xor_weighted(&self, other: &SDR, target_weight: f64, rng: &mut impl Rng) -> SDR {
        if rng.gen::<f64>() < target_weight {
            self.xor(other)  // Preserve target: use XOR
        } else {
            self.or(other)   // Integrate context: use OR
        }
    }

    #[inline]
    pub fn and(&self, other: &SDR) -> SDR {
        let mut out = Vec::new();
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.bits.len() && j < other.bits.len() {
            let (a, b) = (self.bits[i], other.bits[j]);
            if a < b { i += 1; }
            else if a > b { j += 1; }
            else { out.push(a); i += 1; j += 1; }
        }
        let w = out.len();
        SDR { bits: out, d: self.d, w }
    }

    #[inline]
    pub fn overlap(&self, other: &SDR) -> usize {
        let (mut i, mut j, mut count) = (0usize, 0usize, 0usize);
        while i < self.bits.len() && j < other.bits.len() {
            let (a, b) = (self.bits[i], other.bits[j]);
            if a < b { i += 1; }
            else if a > b { j += 1; }
            else { count += 1; i += 1; j += 1; }
        }
        count
    }

    /// Aggressive fatigue thinning (v2.0)
    #[inline]
    pub fn thin(&self, target_w: usize, energy: &[f32]) -> SDR {
        if self.bits.len() <= target_w {
            return self.clone();
        }
        let mut pairs: Vec<(u32, f32)> = self.bits.iter()
            .map(|&b| (b, energy[b as usize]))
            .collect();
        pairs.select_nth_unstable_by(target_w, |a, b|
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        pairs.truncate(target_w);
        let mut out: Vec<u32> = pairs.into_iter().map(|(b, _)| b).collect();
        out.sort_unstable();
        SDR { bits: out, d: self.d, w: target_w }
    }

    /// Hierarchical thinning (v2.0): energy → cluster → relevance
    #[inline]
    pub fn thin_hierarchical(&self, target_w: usize, energy: &[f32], _context_bits: &[u32]) -> SDR {
        if self.bits.len() <= target_w {
            return self.clone();
        }

        // Level 1: Energy-based (1.5× candidates)
        let level1_count = ((target_w as f64 * 1.5) as usize).min(self.bits.len());
        let mut pairs: Vec<(u32, f32)> = self.bits.iter()
            .map(|&b| (b, energy[b as usize]))
            .collect();
        
        if level1_count < pairs.len() {
            pairs.select_nth_unstable_by(level1_count, |a, b|
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        }
        pairs.truncate(level1_count);
        let level1: Vec<u32> = pairs.into_iter().map(|(b, _)| b).collect();

        // Level 2: Cluster-based - group by bit ranges, select best from each
        let cluster_size = 100; // bits per cluster
        let mut clusters: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
        for &bit in &level1 {
            let cluster_id = bit / cluster_size;
            clusters.entry(cluster_id).or_default().push(bit);
        }
        
        let mut level2: Vec<u32> = Vec::new();
        let target_l2 = (target_w as f64 * 1.2) as usize;
        for (_, mut bits) in clusters {
            bits.sort_by_key(|&b| (-energy[b as usize] * 1000.0) as i32);
            level2.push(bits[0]);
            if level2.len() >= target_l2 {
                break;
            }
        }

        // Level 3: Final selection by energy
        level2.sort_by(|&a, &b| energy[b as usize].partial_cmp(&energy[a as usize]).unwrap());
        level2.truncate(target_w);
        level2.sort_unstable();
        
        SDR { bits: level2, d: self.d, w: target_w }
    }

    #[inline]
    pub fn thin_segmented(&self, target_w: usize, segment_size: usize, energy: &[f32]) -> SDR {
        let mut segments: Vec<Vec<u32>> = vec![Vec::new(); target_w];
        for &bit in &self.bits {
            let seg = (bit as usize) / segment_size;
            if seg < target_w { segments[seg].push(bit); }
        }
        let mut out = Vec::with_capacity(target_w);
        for (seg_idx, seg_bits) in segments.iter().enumerate() {
            match seg_bits.len() {
                0 => {
                    let hash_bit = ((seg_idx * 7919) % (target_w * segment_size)) as u32;
                    out.push(hash_bit);
                }
                1 => out.push(seg_bits[0]),
                _ => {
                    let best = seg_bits.iter()
                        .max_by(|&&a, &&b|
                            energy[a as usize].partial_cmp(&energy[b as usize])
                                .unwrap_or(std::cmp::Ordering::Equal))
                        .unwrap();
                    out.push(*best);
                }
            }
        }
        out.sort_unstable();
        SDR { bits: out, d: self.d, w: target_w }
    }

    #[inline]
    pub fn expected_random_overlap(w: usize, d: usize) -> f64 {
        (w * w) as f64 / d as f64
    }

    #[inline]
    pub fn std_random_overlap(w: usize, d: usize) -> f64 {
        let mu = Self::expected_random_overlap(w, d);
        let s = w as f64 / d as f64;
        (mu * (1.0 - s)).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::thread_rng;

    #[test]
    fn test_random_sdr() {
        let mut rng = thread_rng();
        let sdr = SDR::random(1000, 50, &mut rng);
        assert_eq!(sdr.bits.len(), 50);
    }

    #[test]
    fn test_xor_inverse() {
        let mut rng = thread_rng();
        let a = SDR::random(1000, 50, &mut rng);
        let b = SDR::random(1000, 50, &mut rng);
        let c = a.xor(&b).xor(&b);
        assert_eq!(a.overlap(&c), a.w);
    }

    #[test]
    fn test_xor_weighted() {
        let mut rng = thread_rng();
        let a = SDR::random(1000, 50, &mut rng);
        let b = SDR::random(1000, 50, &mut rng);
        let c = a.xor_weighted(&b, 1.0, &mut rng); // 100% target
        assert_eq!(a.overlap(&c), a.w); // Should be identical to a
    }

    #[test]
    fn test_expected_overlap() {
        let mu = SDR::expected_random_overlap(20000, 1000000);
        assert!((mu - 400.0).abs() < 1.0);
    }
}
