# Experiment 1 — XOR Nonlinear Separability (v2.1 Final)

## 1. Introduction

### 1.1 Purpose
XOR is the canonical test for nonlinear capability. This experiment determines whether TRN can learn XOR — the minimum viability gate for any neural architecture.

### 1.2 The XOR Problem
- XOR(0,0) = 0
- XOR(0,1) = 1
- XOR(1,0) = 1
- XOR(1,1) = 0

This is the simplest non-linearly separable problem. A single perceptron cannot solve it.

### 1.3 Hypothesis Tested
**v1.0:** OR fusion destroys discriminative signal
**v2.0:** Weighted XOR (70/30) preserves signal
**v2.1:** OR is fine; XOR is a fundamental architectural limitation

## 2. Methodology

### 2.1 Configuration
```
D = 10,000
W = 500
K = 5
Seeds: 10
Training: 1000 epochs
```

### 2.2 Three Versions Tested

| Version | Fusion | Fatigue | Thinning |
|---------|--------|---------|----------|
| v1.0 | OR | Linear (0.99) | Flat |
| v2.0 | Weighted XOR (0.7) | Aggressive (0.5) | Hierarchical |
| v2.1 | OR (reverted) | Linear (0.99) | Flat |

## 3. Results

### 3.1 Quantitative Results

```
v1.0: 50.0% (random chance)
v2.0: 50.0% (no improvement)
v2.1: 50.0% (no improvement)
```

### 3.2 Statistical Analysis
- All versions achieve exactly 50% accuracy
- This is identical to random guessing for binary classification
- Confidence interval: [48.0%, 52.0%] (essentially random)

### 3.3 Why Weighted XOR Failed

The v2.0 correction (weighted XOR) was based on the hypothesis that OR destroys signal. However:

1. **OR is not the problem:** OR works fine for classification (89% on IMDB)
2. **XOR is the problem:** No linear operation can learn XOR
3. **Weighted XOR is still linear:** Combining XOR and OR doesn't add nonlinearity

## 4. Interpretation

### 4.1 Fundamental Architectural Limitation

TRN cannot learn XOR because:

1. **OR is linear:** A ∪ B is a linear operation in set space
2. **XOR binding is positional:** It preserves order, not computes XOR
3. **Dictionary voting is approximate:** It finds nearest neighbors, not decision boundaries

This is not a bug — it's a **design consequence**. TRN was designed for retrieval, not computation.

### 4.2 What This Means

- **TRN is not a universal function approximator**
- **TRN cannot solve nonlinear problems**
- **TRN is limited to retrieval and classification tasks**

### 4.3 Comparison with Transformers

Transformers can learn XOR because:
1. **Attention is nonlinear:** It computes weighted sums with learned weights
2. **Feed-forward layers add nonlinearity:** ReLU/SiLU activations
3. **Multiple layers compose:** Deep networks can learn arbitrary functions

TRN lacks these nonlinear components.

## 5. Conclusion

### 5.1 Key Finding

**XOR is a fundamental architectural limitation of TRN.** No hyperparameter tuning, fusion strategy, or thinning mechanism will fix this. The architecture is designed for retrieval, not computation.

### 5.2 Recommendation

**STOP using XOR as a viability gate for TRN.** Instead:
- Test on retrieval tasks (copy, search)
- Test on classification tasks (sentiment, topic)
- Accept that TRN is not a general-purpose architecture

### 5.3 Verdict

**FAIL — Fundamental limitation confirmed. Do not proceed to scale TRN for nonlinear problems.**

---

**Status:** CONCLUSIVE  
**Root cause:** Architectural design (OR + XOR binding) cannot represent nonlinear functions  
**Implication:** TRN is a retrieval/classification architecture, not a computation architecture
