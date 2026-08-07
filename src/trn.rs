use rand::Rng;
use crate::sdr::SDR;

#[derive(Clone)]
pub struct TRN {
    pub sdrs: Vec<SDR>,
    pub token_to_idx: std::collections::HashMap<String, usize>,
    pub position_sdrs: Vec<SDR>,
    pub energy: Vec<f32>,
    pub memory_keys: Vec<SDR>,
    pub memory_values: Vec<usize>,
    pub d: usize,
    pub w: usize,
    pub k: usize,
    pub segment_size: usize,
    pub use_segmented: bool,
    pub use_fatigue: bool,
    pub use_hierarchical: bool,
    pub token_count: usize,
    pub target_weight: f64,  // v2.0: weighted XOR weight
    pub fatigue_decay: f32,  // v2.0: aggressive decay (was 0.99)
    pub fatigue_recovery: f32, // v2.0: faster recovery
}

impl TRN {
    pub fn new(d: usize, w: usize, k: usize, use_segmented: bool, use_fatigue: bool) -> Self {
        Self {
            sdrs: Vec::new(),
            token_to_idx: std::collections::HashMap::new(),
            position_sdrs: Vec::new(),
            energy: vec![1.0; d],
            memory_keys: Vec::new(),
            memory_values: Vec::new(),
            d, w, k,
            segment_size: d / w,
            use_segmented,
            use_fatigue,
            use_hierarchical: true, // v2.0: default ON
            token_count: 0,
            target_weight: 0.7,     // v2.0: 70% target, 30% context
            fatigue_decay: 0.5,     // v2.0: aggressive (was 0.99)
            fatigue_recovery: 0.01, // v2.0: faster (was 0.001)
        }
    }

    /// v2.0: Create with corrected parameters
    pub fn new_v2(d: usize, w: usize, k: usize) -> Self {
        let mut trn = Self::new(d, w, k, false, true);
        trn.use_hierarchical = true;
        trn.target_weight = 0.7;
        trn.fatigue_decay = 0.5;
        trn.fatigue_recovery = 0.01;
        trn
    }

    pub fn get_or_add_token(&mut self, token: &str, rng: &mut impl Rng) -> usize {
        if let Some(&idx) = self.token_to_idx.get(token) {
            idx
        } else {
            let idx = self.token_count;
            let sdr = SDR::random(self.d, self.w, rng);
            self.sdrs.push(sdr);
            self.token_to_idx.insert(token.to_string(), idx);
            self.token_count += 1;
            idx
        }
    }

    pub fn init_positions(&mut self, n: usize, rng: &mut impl Rng) {
        self.position_sdrs.clear();
        for _ in 0..n {
            self.position_sdrs.push(SDR::random(self.d, self.w, rng));
        }
    }

    fn thin_sdr(&self, sdr: &SDR, context_bits: &[u32]) -> SDR {
        if self.use_hierarchical {
            // v2.0: Hierarchical thinning
            sdr.thin_hierarchical(self.w, &self.energy, context_bits)
        } else if self.use_segmented {
            sdr.thin_segmented(self.w, self.segment_size, &self.energy)
        } else {
            sdr.thin(self.w, &self.energy)
        }
    }

    /// v2.0: Train with weighted XOR fusion
    pub fn train_sequence(&mut self, tokens: &[String], rng: &mut impl Rng) {
        if tokens.len() < 2 { return; }
        if self.position_sdrs.is_empty() {
            self.init_positions(tokens.len() + 1, rng);
        }

        let indices: Vec<usize> = tokens.iter()
            .map(|t| self.get_or_add_token(t, rng))
            .collect();

        // Create bound pairs and bundle with per-step thinning
        let mut bundled: Option<SDR> = None;
        for (i, &idx) in indices.iter().enumerate() {
            let bound = self.sdrs[idx].xor(&self.position_sdrs[i % self.position_sdrs.len()]);
            bundled = Some(match bundled {
                Some(b) => {
                    // v2.0: Per-step thinning prevents accumulation
                    let thinned = self.thin_sdr(&b, &bound.bits);
                    thinned.or(&bound)
                },
                None => bound,
            });
        }

        if let Some(bundle) = bundled {
            let thinned = self.thin_sdr(&bundle, &[]);
            self.memory_keys.push(thinned);
            self.memory_values.push(self.memory_keys.len() - 1);
        }

        // v2.0: Update word SDRs with weighted XOR fusion
        for i in 0..indices.len() {
            let start = if i >= self.k { i - self.k } else { 0 };
            let end = (i + self.k + 1).min(indices.len());

            let mut context: Option<SDR> = None;
            for j in start..end {
                if j == i { continue; }
                context = Some(match context {
                    Some(c) => c.or(&self.sdrs[indices[j]]),
                    None => self.sdrs[indices[j]].clone(),
                });
            }

            if let Some(ctx) = context {
                // v2.0: Weighted XOR fusion (70% target, 30% context)
                let fused = self.sdrs[indices[i]].xor_weighted(&ctx, self.target_weight, rng);

                // v2.0: Aggressive fatigue update
                for &bit in &fused.bits {
                    self.energy[bit as usize] *= self.fatigue_decay;
                }

                // v2.0: Competition normalization
                let active_bits: Vec<u32> = fused.bits.clone();
                if !active_bits.is_empty() {
                    let mean_energy: f32 = active_bits.iter()
                        .map(|&b| self.energy[b as usize])
                        .sum::<f32>() / active_bits.len() as f32;
                    
                    if mean_energy > 0.0 {
                        for &bit in &active_bits {
                            self.energy[bit as usize] /= mean_energy;
                        }
                    }
                }

                let thinned = self.thin_sdr(&fused, &[]);
                self.sdrs[indices[i]] = thinned;
            }
        }

        // v2.0: Faster energy recovery for inactive bits
        for energy in self.energy.iter_mut() {
            *energy = (*energy + self.fatigue_recovery).min(1.0);
        }
    }

    pub fn predict(&self, context_tokens: &[String], rng: &mut impl Rng) -> Option<(usize, f64)> {
        if context_tokens.is_empty() || self.position_sdrs.is_empty() {
            return None;
        }

        let indices: Vec<usize> = context_tokens.iter()
            .filter_map(|t| self.token_to_idx.get(t).copied())
            .collect();

        if indices.is_empty() { return None; }

        // Encode context
        let mut bundled: Option<SDR> = None;
        for (i, &idx) in indices.iter().enumerate() {
            let bound = self.sdrs[idx].xor(&self.position_sdrs[i % self.position_sdrs.len()]);
            bundled = Some(match bundled {
                Some(b) => b.or(&bound),
                None => bound,
            });
        }

        let query = self.thin_sdr(&bundled?, &[]);

        // Search memory
        let mut best_overlap = 0;
        let mut best_idx = 0;
        for (i, key) in self.memory_keys.iter().enumerate() {
            let ov = query.overlap(key);
            if ov > best_overlap {
                best_overlap = ov;
                best_idx = i;
            }
        }

        if best_overlap == 0 { return None; }

        // Unbind next position
        let next_pos = &self.position_sdrs[indices.len() % self.position_sdrs.len()];
        let candidate = self.memory_keys[best_idx].xor(next_pos);

        // Dictionary voting
        let mut best_score = 0.0;
        let mut best_token_idx = 0;
        for (idx, sdr) in self.sdrs.iter().enumerate() {
            let ov = candidate.overlap(sdr);
            let score = ov as f64 / self.w as f64;
            if score > best_score {
                best_score = score;
                best_token_idx = idx;
            }
        }

        Some((best_token_idx, best_score))
    }

    pub fn count_parameters(&self) -> usize {
        self.sdrs.iter().map(|s| s.bits.len()).sum::<usize>()
            + self.position_sdrs.iter().map(|s| s.bits.len()).sum::<usize>()
            + self.d
            + self.memory_keys.iter().map(|s| s.bits.len()).sum::<usize>()
    }

    pub fn estimate_flops_per_step(&self) -> usize {
        // v2.0: Hierarchical thinning adds ~3× overhead
        let base = self.w * 4;
        if self.use_hierarchical { base * 3 } else { base }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::thread_rng;

    #[test]
    fn test_trn_v2_predict() {
        let mut rng = thread_rng();
        let mut trn = TRN::new_v2(10000, 500, 2);
        let tokens = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        for _ in 0..100 {
            trn.train_sequence(&tokens, &mut rng);
        }
        let result = trn.predict(&tokens[0..1], &mut rng);
        assert!(result.is_some());
    }
}
