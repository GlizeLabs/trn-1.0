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
    pub token_count: usize,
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
            token_count: 0,
        }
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

    fn thin_sdr(&self, sdr: &SDR) -> SDR {
        if self.use_segmented {
            sdr.thin_segmented(self.w, self.segment_size, &self.energy)
        } else if self.use_fatigue {
            sdr.thin(self.w, &self.energy)
        } else {
            sdr.thin(self.w, &self.energy)
        }
    }

    pub fn train_sequence(&mut self, tokens: &[String], rng: &mut impl Rng) {
        if tokens.len() < 2 { return; }
        if self.position_sdrs.is_empty() {
            self.init_positions(tokens.len() + 1, rng);
        }

        let indices: Vec<usize> = tokens.iter()
            .map(|t| self.get_or_add_token(t, rng))
            .collect();

        // Create bound pairs and bundle
        let mut bundled: Option<SDR> = None;
        for (i, &idx) in indices.iter().enumerate() {
            let bound = self.sdrs[idx].xor(&self.position_sdrs[i % self.position_sdrs.len()]);
            bundled = Some(match bundled {
                Some(b) => b.or(&bound),
                None => bound,
            });
        }

        if let Some(bundle) = bundled {
            let thinned = self.thin_sdr(&bundle);
            self.memory_keys.push(thinned);
            self.memory_values.push(self.memory_keys.len() - 1);
        }

        // Update word SDRs via contextual fusion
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
                let fused = self.sdrs[indices[i]].or(&ctx);

                // Update energy
                for &bit in &fused.bits {
                    self.energy[bit as usize] *= 0.99;
                }

                let thinned = self.thin_sdr(&fused);
                self.sdrs[indices[i]] = thinned;
            }
        }

        // Recover energy for inactive bits
        for energy in self.energy.iter_mut() {
            *energy = (*energy + 0.001).min(1.0);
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

        let query = self.thin_sdr(&bundled?);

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
        self.w * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::thread_rng;

    #[test]
    fn test_trn_predict() {
        let mut rng = thread_rng();
        let mut trn = TRN::new(10000, 500, 2, false, true);
        let tokens = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        for _ in 0..100 {
            trn.train_sequence(&tokens, &mut rng);
        }
        let result = trn.predict(&tokens[0..1], &mut rng);
        assert!(result.is_some());
    }
}
