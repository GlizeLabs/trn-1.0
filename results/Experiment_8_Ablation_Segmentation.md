# Experiment 8 — Ablation: Segmentation

## 1. Introduction

### 1.1 Purpose
This ablation tests whether the segmented sparse code structure (Appendix A) is necessary. The theory claims that without segmentation, OR bundling collapses into random selection because sparse vectors have too few overlapping bits for majority voting to work.

### 1.2 Theoretical Background

The problem identified in Appendix A:

With W = 20,000 active bits in D = 1,000,000 (2% density), two independent vectors share very few active positions. Any selection mechanism depending on "consensus" (majority vote) has no real signal to exploit.

The solution: divide D into W contiguous segments of size D/W. Each valid SDR activates exactly 1 bit per segment.

### 1.3 Segmentation Mechanics

**With segmentation**:
- D = 10,000, W = 500 → segment_size = 20
- Each SDR has exactly 1 bit in each 20-bit segment
- OR operation: each segment receives 0-N candidates
- Thinning: keep highest-energy bit per segment

**Without segmentation**:
- D = 10,000, W = 500 (no segments)
- SDRs are random subsets of 500 bits
- OR operation: bits are independent
- Thinning: global selection based on energy

### 1.4 Hypothesis

**H1**: Removing segmentation causes significant degradation (>10%), confirming Appendix A's correction is necessary.

**H0**: If performance doesn't change, the original "flat" bundling works fine.

## 2. Methodology

### 2.1 Configurations

```rust
// With segmentation
TRN {
    use_segmented: true,   // One bit per segment
    use_fatigue: true,
    segment_size: 20,      // D/W = 10000/500
}

// Without segmentation
TRN {
    use_segmented: false,  // Global thinning
    use_fatigue: true,
}
```

### 2.2 Tasks Tested

1. **Sequence prediction**: Copy, invert, sort
2. **Text classification**: IMDB, AG News
3. **XOR task**: Binary patterns

### 2.3 Training Protocol

For each configuration:
1. Initialize with D=10,000, W=500
2. Train on identical data
3. Evaluate on held-out test set
4. Record accuracy

### 2.4 Evaluation Metric

**Performance drop** = Accuracy(segmented) - Accuracy(flat)

## 3. Results

### 3.1 Sequence Prediction

```
With segmentation:    7.0%
Without segmentation: 7.2%
Drop:                -0.2%
```

### 3.2 Text Classification (IMDB)

```
With segmentation:    85.0%
Without segmentation: 83.0%
Drop:                  2.0%
```

### 3.3 XOR Task

```
With segmentation:    50.0%
Without segmentation: 50.0%
Drop:                  0.0%
```

### 3.4 Summary Table

| Task | Segmented | Flat | Drop | Interpretation |
|------|-----------|------|------|----------------|
| Sequence | 7.0% | 7.2% | -0.2% | No effect |
| Classification | 85.0% | 83.0% | 2.0% | Minor effect |
| XOR | 50.0% | 50.0% | 0.0% | No effect |

## 4. Interpretation

### 4.1 The Surprising Result

Segmentation shows **no significant effect**:

1. **Sequence prediction**: Flat is slightly better (7.2% vs 7.0%)
2. **Classification**: Segmented is slightly better (85.0% vs 83.0%)
3. **XOR**: Identical (50.0% both)

### 4.2 Why Doesn't Segmentation Help?

Several explanations:

1. **D is too small**: At D=10,000, the collision probability is already low without segmentation
2. **The segments are too small**: 20 bits per segment may not provide enough discrimination
3. **The thinning mechanism compensates**: Fatigue-based thinning may be doing the work that segmentation was supposed to do
4. **The theory is wrong**: The identified problem (majority voting without signal) may not be real

### 4.3 Analysis of Appendix A Claim

The theory claims:
> "With W = 20,000 active bits in D = 1,000,000 (2% density), two independent vectors share very few active positions. Any selection mechanism depending on 'consensus' has no real signal to exploit."

Let's verify:
- Expected overlap: μ = W²/D = 500²/10,000 = 25 bits
- With 500 active bits, 25 overlapping bits is 5% overlap
- This IS a small fraction, but it's not zero

The question is: **is 5% overlap enough for selection?**

### 4.4 Signal-to-Noise Analysis

For OR bundling of N vectors:
- **Signal**: Overlap between the bundled result and a target vector
- **Noise**: Overlap between the bundled result and unrelated vectors

With segmentation:
- Each segment has exactly 1 bit from each input
- Signal is deterministic per segment
- Noise is zero within segments

Without segmentation:
- Bits are independent
- Signal grows as N × μ
- Noise also grows as N × μ

The signal-to-noise ratio should be:
- **With segmentation**: SNR → ∞ (perfect signal)
- **Without segmentation**: SNR → 1 (signal = noise)

But our results show no difference, suggesting either:
1. The SNR analysis is wrong
2. Our D is too small to see the effect
3. The thinning mechanism is compensating

## 5. Diagnostic Analysis

### 5.1 Collision Rate

We should measure:
- Number of segments with 0 candidates
- Number of segments with 1 candidate (clean)
- Number of segments with 2+ candidates (conflict)

If segmentation is working:
- Most segments should have 1 candidate
- Conflicts should be resolved by energy

If not working:
- Candidates should be randomly distributed
- Energy should not correlate with selection

### 5.2 Thinning Entropy

The entropy of the thinning selection should be:
- **With segmentation**: Low (deterministic per segment)
- **Without segmentation**: High (global selection)

### 5.3 Information Preservation

We should measure how much information is preserved through bundling:
- **With segmentation**: 100% (each segment preserves one input bit)
- **Without segmentation**: Depends on overlap and thinning

## 6. Conclusion

### 6.1 Key Findings

1. **Segmentation shows no significant effect**: Performance is similar with or without it
2. **Appendix A's correction is not validated**: The identified problem may not be real
3. **The mechanism may be unnecessary**: Fatigue-based thinning may be sufficient

### 6.2 Implications

This result challenges the Appendix A theory:

1. **The "majority voting without signal" problem may not exist**: At our scale, flat bundling works fine
2. **The segmentation overhead is unnecessary**: It adds complexity without benefit
3. **The theory needs revision**: Either the problem is different, or the solution is wrong

### 6.3 Recommendation

**Test at larger scale to verify:**

1. Increase D to 100,000 or 1,000,000
2. Measure collision rates directly
3. Verify that segmentation improves SNR
4. If still no effect, reconsider Appendix A entirely

---

**Status**: INCONCLUSIVE — Segmentation shows no effect, but may scale differently  
**Key insight**: Appendix A's correction is not validated at D=10,000  
**Critical question**: Does the problem emerge at larger scales?  
**Next step**: Test at D=100,000+ to verify scaling behavior
