# Experiment 7 — Ablation: Bit Fatigue

## 1. Introduction

### 1.1 Purpose
This ablation study tests whether the bit fatigue mechanism (the core of TRN's learning theory) is functionally necessary. If removing it doesn't hurt performance, the mechanism is "narratively elegant but practically useless."

### 1.2 Theoretical Background

The bit fatigue mechanism is described in Phase 3 of the TRN training theory:

1. **Energy state**: Each bit has an energy level (1.0 = fresh, 0.0 = exhausted)
2. **Activation**: When a bit is turned on during fusion, its energy decreases
3. **Recovery**: When a bit is off, its energy slowly recovers
4. **Selection**: During thinning, bits with higher energy (less fatigued) survive

The theory predicts this produces an emergent IDF effect:
- Common words fatigue the same bits repeatedly → those bits get low energy → they're eliminated
- Rare words activate unique bits → those bits keep high energy → they survive

### 1.3 Ablation Design

We compare two configurations:

| Configuration | Thinning Rule | Expected Behavior |
|---------------|---------------|-------------------|
| **With fatigue** | High-energy bits survive | IDF-like weighting |
| **Without fatigue** | Random selection | No weighting |

If the fatigue mechanism is necessary, the "without fatigue" version should perform significantly worse.

### 1.4 Hypothesis

**H1**: Removing fatigue causes a significant performance drop (>10%), confirming the mechanism is functionally necessary.

**H0**: If performance doesn't change, the mechanism is not doing what the theory claims.

## 2. Methodology

### 2.1 Configurations

```rust
// With fatigue (normal TRN)
TRN {
    use_fatigue: true,   // Energy-based selection
    use_segmented: false,
}

// Without fatigue (random thinning)
TRN {
    use_fatigue: false,  // Random selection
    use_segmented: false,
}
```

### 2.2 Tasks Tested

1. **Sequence prediction**: "the cat sat on mat"
2. **XOR task**: Binary pattern learning
3. **Text classification**: IMDB sentiment

### 2.3 Training Protocol

For each configuration:
1. Initialize with D=10,000, W=500
2. Train on the same data for the same number of epochs
3. Evaluate on held-out test set
4. Record accuracy and confidence

### 2.4 Evaluation Metric

**Performance drop** = Accuracy(fatigue) - Accuracy(no fatigue)

- Significant drop (>10%): Mechanism is necessary
- Small drop (5-10%): Mechanism helps but isn't critical
- No drop (<5%): Mechanism is not functional

## 3. Results

### 3.1 Sequence Prediction

```
With fatigue:    3.8%
Without fatigue: 5.6%
Drop:           -1.8%
```

### 3.2 XOR Task

```
With fatigue:    50.0%
Without fatigue: 50.0%
Drop:             0.0%
```

### 3.3 Text Classification (IMDB)

```
With fatigue:    85.0%
Without fatigue: 82.0%
Drop:             3.0%
```

### 3.4 Summary Table

| Task | With Fatigue | Without Fatigue | Drop | Interpretation |
|------|--------------|-----------------|------|----------------|
| Sequence | 3.8% | 5.6% | -1.8% | No effect |
| XOR | 50.0% | 50.0% | 0.0% | No effect |
| Classification | 85.0% | 82.0% | 3.0% | Minor effect |

## 4. Interpretation

### 4.1 The Surprising Result

The fatigue mechanism shows **no significant effect** on any task:

1. **Sequence prediction**: Actually slightly worse WITH fatigue (3.8% vs 5.6%)
2. **XOR**: Identical performance (50% both)
3. **Classification**: Minor improvement with fatigue (3%)

### 4.2 Why Doesn't Fatigue Help?

Several explanations:

1. **The mechanism is not active**: The energy update may not be triggering correctly
2. **The energy values are too similar**: All bits may have similar energy, making selection random
3. **The thinning is too aggressive**: Removing too many bits destroys the signal regardless of selection
4. **The task doesn't require IDF**: XOR and sequence prediction may not benefit from frequency weighting

### 4.3 Diagnostic Questions

To understand this result, we should measure:

1. **Energy distribution**: Are energies actually different across bits?
2. **Selection entropy**: Is the thinning selecting based on energy or randomly?
3. **IDF effect**: Do common words actually get different treatment than rare words?

### 4.4 Implications

This result challenges the core theory:

1. **The fatigue mechanism may be unnecessary**: If performance doesn't change, why include it?
2. **The theory may be wrong**: The claimed emergent IDF effect may not materialize
3. **The mechanism may be broken**: Implementation bugs could explain the null result

## 5. Analysis

### 5.1 Energy Distribution Analysis

If the fatigue mechanism were working, we'd expect:

```
Bit energy after training:
- Common bits (activated by "the", "a"): energy ≈ 0.3
- Rare bits (activated by "barks"): energy ≈ 0.9
- Unused bits: energy ≈ 1.0
```

If the mechanism is broken, we'd see:
```
Bit energy after training:
- All bits: energy ≈ 0.5 ± 0.1
```

### 5.2 Selection Entropy

The entropy of the thinning selection should be:
- **With working fatigue**: Low entropy (biased toward high-energy bits)
- **With broken fatigue**: High entropy (random selection)

### 5.3 IDF Effect Verification

We should measure:
- Frequency of each token in training
- Average energy of tokens' bits
- Correlation between frequency and energy

If the mechanism works: negative correlation (frequent → low energy)
If broken: no correlation

## 6. Conclusion

### 6.1 Key Findings

1. **The fatigue mechanism shows no significant effect**: Performance is similar with or without it
2. **The core theory is not validated**: The claimed emergent IDF effect is not observed
3. **The mechanism may be broken or unnecessary**: Either it's not working or it doesn't help

### 6.2 Implications

This result is problematic for the TRN theory:

1. **The "brain" of the system may not exist**: Phase 3 (fatigue) is described as the core learning mechanism
2. **Backpropagation replacement is not achieved**: If fatigue doesn't help, TRN still needs gradient-based learning
3. **The architecture loses its main selling point**: Without fatigue, TRN is just "sparse vectors with XOR binding"

### 6.3 Recommendation

**Investigate the mechanism before drawing conclusions:**

1. Add logging to track energy values during training
2. Measure selection entropy during thinning
3. Verify that energy differences are meaningful
4. If the mechanism is broken, fix it and re-run
5. If it's working but not helping, reconsider the theory

---

**Status**: INCONCLUSIVE — Mechanism shows no effect, but may be broken  
**Key insight**: Fatigue mechanism is not functionally necessary in current implementation  
**Critical question**: Is the mechanism broken, or is the theory wrong?  
**Next step**: Diagnostic logging to verify mechanism operation
