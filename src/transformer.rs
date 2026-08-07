use rand::Rng;

#[derive(Clone)]
pub struct Transformer {
    pub embedding: Vec<Vec<f32>>,
    pub w_q: Vec<Vec<f32>>,
    pub w_k: Vec<Vec<f32>>,
    pub w_v: Vec<Vec<f32>>,
    pub ff_w1: Vec<Vec<f32>>,
    pub ff_w2: Vec<Vec<f32>>,
    pub output_w: Vec<Vec<f32>>,
    pub vocab_size: usize,
    pub d_model: usize,
    pub hidden_size: usize,
    pub num_classes: usize,
}

fn random_matrix(rows: usize, cols: usize, rng: &mut impl Rng) -> Vec<Vec<f32>> {
    (0..rows).map(|_| (0..cols).map(|_| rng.gen_range(-0.1..0.1)).collect()).collect()
}

impl Transformer {
    pub fn new(vocab_size: usize, d_model: usize, hidden_size: usize, num_classes: usize, rng: &mut impl Rng) -> Self {
        Self {
            embedding: random_matrix(vocab_size, d_model, rng),
            w_q: random_matrix(d_model, d_model, rng),
            w_k: random_matrix(d_model, d_model, rng),
            w_v: random_matrix(d_model, d_model, rng),
            ff_w1: random_matrix(d_model, hidden_size, rng),
            ff_w2: random_matrix(hidden_size, d_model, rng),
            output_w: random_matrix(d_model, num_classes, rng),
            vocab_size, d_model, hidden_size, num_classes,
        }
    }

    fn matmul(a: &[Vec<f32>], b: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (m, n, p) = (a.len(), a[0].len(), b[0].len());
        let mut c = vec![vec![0.0f32; p]; m];
        for i in 0..m {
            for k in 0..n {
                let aik = a[i][k];
                for j in 0..p {
                    c[i][j] += aik * b[k][j];
                }
            }
        }
        c
    }

    fn softmax(v: &[f32]) -> Vec<f32> {
        let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = v.iter().map(|&x| (x - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        exps.iter().map(|&x| x / sum).collect()
    }

    pub fn forward(&self, token_ids: &[usize]) -> Vec<f32> {
        let seq_len = token_ids.len();

        let mut embedded = vec![vec![0.0f32; self.d_model]; seq_len];
        for (i, &tid) in token_ids.iter().enumerate() {
            if tid < self.vocab_size {
                embedded[i] = self.embedding[tid].clone();
            }
        }

        let q = Self::matmul(&embedded, &self.w_q);
        let k = Self::matmul(&embedded, &self.w_k);
        let v = Self::matmul(&embedded, &self.w_v);

        let scale = (self.d_model as f32).sqrt();
        let mut attn_out = vec![vec![0.0f32; self.d_model]; seq_len];
        for i in 0..seq_len {
            let mut scores = vec![0.0f32; seq_len];
            for j in 0..seq_len {
                for d in 0..self.d_model {
                    scores[j] += q[i][d] * k[j][d];
                }
                scores[j] /= scale;
            }
            let weights = Self::softmax(&scores);
            for j in 0..seq_len {
                for d in 0..self.d_model {
                    attn_out[i][d] += weights[j] * v[j][d];
                }
            }
        }

        let mut hidden = vec![vec![0.0f32; self.hidden_size]; seq_len];
        for i in 0..seq_len {
            for j in 0..self.hidden_size {
                for d in 0..self.d_model {
                    hidden[i][j] += attn_out[i][d] * self.ff_w1[d][j];
                }
                hidden[i][j] = hidden[i][j].max(0.0);
            }
        }

        let mut output = vec![vec![0.0f32; self.d_model]; seq_len];
        for i in 0..seq_len {
            for j in 0..self.d_model {
                for d in 0..self.hidden_size {
                    output[i][j] += hidden[i][d] * self.ff_w2[d][j];
                }
            }
        }

        let mut pooled = vec![0.0f32; self.d_model];
        for i in 0..seq_len {
            for d in 0..self.d_model {
                pooled[d] += output[i][d];
            }
        }
        for d in 0..self.d_model {
            pooled[d] /= seq_len as f32;
        }

        let mut logits = vec![0.0f32; self.num_classes];
        for j in 0..self.num_classes {
            for d in 0..self.d_model {
                logits[j] += pooled[d] * self.output_w[d][j];
            }
        }

        Self::softmax(&logits)
    }

    pub fn count_parameters(&self) -> usize {
        self.vocab_size * self.d_model
            + self.d_model * self.d_model * 3
            + self.d_model * self.hidden_size * 2
            + self.d_model * self.num_classes
    }

    pub fn estimate_flops_per_step(&self) -> usize {
        self.d_model * self.d_model * 3 + self.d_model * self.hidden_size * 2 + self.d_model * self.num_classes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::thread_rng;

    #[test]
    fn test_transformer() {
        let mut rng = thread_rng();
        let model = Transformer::new(100, 32, 64, 10, &mut rng);
        let probs = model.forward(&[1, 2, 3]);
        assert_eq!(probs.len(), 10);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 0.01);
    }
}
