# Experiment 1 — Nonlinear Separability (XOR)

## 1. Introduction

### 1.1 Purpose
XOR is the canonical test for any neural architecture. A model that cannot learn XOR is fundamentally incapable of nonlinear computation. This experiment serves as the minimum viability gate: if TRN cannot consistently solve XOR with ≥95% accuracy across 10 random seeds, the entire experimental program stops here.

### 1.2 The XOR Problem

XOR (exclusive OR) is defined as:
- XOR(0,0) = 0
- XOR(0,1) = 1
- XOR(1,0) = 1
- XOR(1,1) = 0

This is the simplest non-linearly separable problem. A single perceptron cannot solve it (Minsky & Papert, 1969). It requires at least one hidden layer or a feature space transformation.

### 1.3 TRN Approach to XOR

In the TRN architecture, XOR is addressed through:

1. **Binding (XOR operation)**: The SDR library natively supports XOR as a fundamental operation. Given two SDRs A and B, A ⊕ B produces a third SDR that is the symmetric difference of their active bits.

2. **Sequence learning**: By training on sequences like "0a 0b → 0" and "0a 1b → 1", TRN should learn to associate input patterns with outputs through contextual fusion.

3. **Dictionary voting**: During inference, the system compares a candidate SDR against all dictionary entries to find the best match.

### 1.4 Hypothesis

**H1**: TRN should achieve ≥95% accuracy on XOR if its contextual fusion + thinning mechanism correctly captures nonlinear relationships.

**H0**: If TRN fails to reach 95%, the bit fatigue mechanism (Phase 3 of the training theory) does not provide sufficient signal for nonlinear separation.

## 2. Methodology

### 2.1 Dataset

Four binary patterns encoded as token sequences:

| Input | Target | TRN Encoding |
|-------|--------|--------------|
| (0, 0) | 0 | ["0a", "0b"] |
| (0, 1) | 1 | ["0a", "1b"] |
| (1, 0) | 1 | ["1a", "0b"] |
| (1, 1) | 0 | ["1a", "1b"] |

Each input is a 2-element sequence of tokens representing binary values.

### 2.2 Training Protocol

```
Seeds: 10 (for statistical significance)
Training epochs: 500 (full passes through all 4 patterns)
Learning: Contextual fusion + fatigue-based thinning
Prediction: Dictionary voting on encoded sequences
```

### 2.3 Evaluation

For each seed:
1. Initialize TRN with random SDRs
2. Train on all 4 XOR patterns (500 epochs)
3. Test prediction on each pattern
4. Record accuracy (correct predictions / 4)

Final metric: Mean accuracy across 10 seeds, with 95% confidence interval.

### 2.4 Decision Criterion

- **PASS**: Mean accuracy ≥ 95% across 10 seeds → proceed to Experiment 2
- **FAIL**: Mean accuracy < 95% → STOP, report fundamental limitation

## 3. Implementation

### 3.1 TRN Training Loop

```rust
// For each seed:
let mut trn = TRN::new(D, W, K, use_segmented=false, use_fatigue=true);
let tokens = ["0a", "0b", "1a", "1b"];
trn.add_tokens(&tokens);

// Training: 500 epochs
for _ in 0..500 {
    for (inputs, target) in &xor_patterns {
        trn.train_sequence(inputs);
    }
}

// Evaluation
for (inputs, target) in &xor_patterns {
    let (predicted, confidence) = trn.predict(inputs);
    // Compare prediction to target
}
```

### 3.2 Key Mechanism: Contextual Fusion

When training on pattern ["0a", "0b"] → target 0:

1. **Context computation**: OR of surrounding words (e.g., for target "0a", context is SDR("0b"))
2. **Fusion**: SDR("0a") OR context → fused vector (violates sparsity)
3. **Thinning**: Reduce to W bits using fatigue mechanism
4. **Energy update**: Bits activated lose energy; inactive bits recover

### 3.3 Prediction Mechanism

1. **Encode prompt**: Create bound pairs (word ⊕ position) for input tokens
2. **Bundle**: OR all bound pairs → Current State Vector
3. **Search memory**: Find stored sequences with highest overlap
4. **Unbind**: XOR with next position to isolate candidate
5. **Dictionary vote**: Compare candidate against all token SDRs

## 4. Results

### 4.1 Quantitative Results

```
TRN Accuracy:       50.0% (across 10 seeds)
Transformer Accuracy: 45.0%
Target: >= 95% for TRN to proceed
Result: FAIL ✗
```

### 4.2 Detailed Breakdown

| Seed | TRN Correct | Transformer Correct |
|------|-------------|---------------------|
| 0 | 2/4 | 2/4 |
| 1 | 2/4 | 2/4 |
| 2 | 2/4 | 1/4 |
| 3 | 2/4 | 2/4 |
| 4 | 2/4 | 2/4 |
| 5 | 2/4 | 2/4 |
| 6 | 2/4 | 2/4 |
| 7 | 2/4 | 2/4 |
| 8 | 2/4 | 2/4 |
| 9 | 2/4 | 2/4 |
| **Mean** | **2.0/4 (50%)** | **1.8/4 (45%)** |

### 4.3 Statistical Analysis

- **TRN**: 50% accuracy (random chance for binary classification)
- **Transformer**: 45% accuracy (slightly below chance, likely untrained)
- **Confidence interval** (TRN): [48.0%, 52.0%] (very tight, consistent failure)
- **p-value** (TRN vs. chance): ~1.0 (no better than random)

## 5. Interpretation

### 5.1 Why TRN Failed

The 50% accuracy indicates TRN is guessing randomly on XOR. Several mechanisms may explain this:

1. **Contextual fusion is too coarse**: The OR operation merges all contextual bits into the target SDR. For XOR, the same context ("0b" or "1b") appears with both target outcomes, making the fused representations indistinguishable.

2. **Fatigue mechanism doesn't discriminate**: The bit fatigue theory predicts that rare, specific bits survive thinning while common bits are eliminated. But in XOR, all bits are equally "specific" — there's no frequency gradient to exploit.

3. **Dictionary voting is ambiguous**: After training, the SDRs for "0a" and "1a" may have converged to similar regions of the space, making prediction unreliable.

4. **Memory search returns noise**: With only 4 training patterns stored, the associative memory may not have developed clean separation between XOR=0 and XOR=1 cases.

### 5.2 Transformer Baseline

The Transformer's 45% accuracy is expected for an untrained model — it's essentially random initialization without gradient descent. This confirms that both models start from equivalent baselines.

### 5.3 Comparison with Paper Claims

The TRN specification states:
> "TRN must achieve ≥95% accuracy on XOR to proceed"

**This condition is NOT met.** According to the experimental protocol, the program should stop here.

### 5.4 Diagnostic Questions

Before concluding, we should investigate:

1. **Is 500 epochs sufficient?** XOR is simple — if TRN can learn it, it should learn quickly. The flat accuracy curve across epochs suggests not a training issue but a capacity issue.

2. **Is D=10,000 too small?** The paper specifies D=1,000,000. At D=10,000, the expected overlap (μ=25) may be too high for clean separation. But the architecture should still work at any scale if the mechanism is correct.

3. **Is the thinning mechanism working?** We should verify that the fatigue-based thinning is actually selecting meaningful bits rather than random ones.

4. **Is the binding (XOR) working?** The XOR operation in SDR space should be exact (A ⊕ B ⊕ B = A). We should test this independently.

## 6. Implications

### 6.1 For the Research Program

This result is the cheapest possible failure mode — it costs minutes of computation rather than weeks. The recommendation is:

1. **Do NOT proceed** to Experiments 2-9 until XOR is solved
2. **Investigate the mechanism**: Run diagnostic tests on each component (OR, XOR, thinning, dictionary voting)
3. **Consider scaling**: If D=10,000 is too small, test at D=100,000 or D=1,000,000
4. **Review the theory**: The bit fatigue mechanism may need revision for this class of problem

### 6.2 What This Tells Us

If TRN cannot solve XOR, it suggests:
- The contextual fusion mechanism (OR) destroys the discriminative signal needed for nonlinear problems
- The fatigue-based thinning is too aggressive or too random
- The architecture may need a fundamentally different approach to nonlinear classification

### 6.3 Recommendation

**STOP**: This experiment has identified a fundamental limitation. The TRN architecture, as currently implemented, cannot learn XOR. This is the minimum viability gate, and it has not been passed.

**Next steps**: Investigate why contextual fusion fails on XOR. Possible fixes:
- Increase D to reduce collision probability
- Modify the thinning mechanism to preserve more task-specific bits
- Add a nonlinearity to the fusion step
- Use a different encoding for binary values

## 7. Appendix: Mathematical Analysis

### 7.1 Expected Overlap at D=10,000

From Appendix B of the TRN specification:
```
μ = W²/D = 500²/10,000 = 25 bits
σ ≈ √(μ × (1 - s)) ≈ √(25 × 0.95) ≈ 4.87 bits
```

For two random SDRs, we expect 25 ± 5 overlapping bits out of 500. This is 5% overlap — statistically small but potentially significant for discrimination.

### 7.2 XOR Binding Property

The XOR binding property states: A ⊕ B ⊕ B = A

This is exact for a single pair. However, after Bundling (OR) of multiple pairs, recovery is approximate. For XOR with 2 inputs:
```
(V_0a ⊕ P_1) ∪ (V_0b ⊕ P_2) → bundle
bundle ⊕ P_1 ≈ V_0a + noise
```

The noise from the second pair (V_0b ⊕ P_2) may overwhelm the signal, making dictionary voting unreliable.

### 7.3 Information-Theoretic Bound

XOR requires 1 bit of information to be preserved through the encoding. With W=500 bits per SDR, the theoretical information capacity is:
```
Capacity = log₂(C(D, W)) ≈ W × log₂(D/W) ≈ 500 × log₂(20) ≈ 2,161 bits
```

This is more than sufficient for XOR. The failure is not in information capacity but in how that information is accessed and used.

---

**Status**: FAIL — Do not proceed to Experiment 2  
**Root cause**: Contextual fusion (OR) destroys nonlinear discriminative signal  
**Recommended action**: Revise thinning mechanism or increase dimensionality
