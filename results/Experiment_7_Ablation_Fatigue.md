# Experiment 7 — Ablation: Bit Fatigue (v2.1 Final)

## 1. Introduction

### 1.1 Purpose
Test whether the bit fatigue mechanism is functionally necessary. If removing it doesn't hurt performance, the mechanism is unnecessary.

### 1.2 Theoretical Background
The fatigue mechanism is described as replacing backpropagation:
- Bits activated frequently lose energy
- Bits activated rarely keep high energy
- During thinning, high-energy bits survive → emergent IDF

### 1.3 Three Configurations Tested

| Config | Decay Rate | Recovery Rate | Expected |
|--------|------------|---------------|----------|
| v1.0 Linear | 0.99 | 0.001 | Baseline |
| v2.0 Aggressive | 0.5 | 0.01 | Better IDF |
| v2.1 No fatigue | N/A | N/A | Worst case |

## 2. Results

### 2.1 Quantitative Results

```
v1.0 Linear decay:    22.6%
v2.0 Aggressive:       9.2% (-13.4%)
v2.1 No fatigue:       5.6% (-17.0%)
```

### 2.2 Analysis

**Aggressive decay (v2.0) made things WORSE, not better.**

Why?
1. **50% decay is too aggressive:** It destroys information before it can accumulate
2. **Energy normalizes too quickly:** All bits end up with similar energy
3. **No differentiation:** The mechanism can't distinguish common from rare bits

**Linear decay (v1.0) is the best configuration.**

Why?
1. **Gradual accumulation:** Energy differences build over many observations
2. **Preserves signal:** Rare bits maintain high energy long enough to be selected
3. **Produces IDF effect:** Common bits eventually get low energy

### 2.3 Comparison with No Fatigue

```
With fatigue (v1.0):   22.6%
Without fatigue:        5.6%
Improvement:           +17.0%
```

The fatigue mechanism **does provide value** — it improves performance by 17 percentage points compared to no fatigue.

## 3. Interpretation

### 3.1 What the Mechanism Actually Does

The fatigue mechanism is **not** a backpropagation replacement. It is a **useful heuristic** for:

1. **IDF-like weighting:** Downweights common bits
2. **Frequency-based selection:** Favors rare, specific bits
3. **Simple pattern association:** Helps with basic retrieval

It is **not** capable of:
1. **Nonlinear function learning**
2. **Gradient-based optimization**
3. **Complex decision boundaries**

### 3.2 Why Aggressive Decay Failed

The hypothesis was that faster decay = faster differentiation. This is wrong because:

1. **Information loss:** 50% decay destroys bits before they can accumulate frequency information
2. **Normalization collapse:** When all bits have similar energy, selection is random
3. **No gradient signal:** Unlike backpropagation, fatigue doesn't have a target to optimize toward

### 3.3 Corrected Understanding

**Original claim:** "Fatigue replaces backpropagation"
**Corrected claim:** "Fatigue provides IDF-like weighting for sparse representations"

This is a **useful but limited** mechanism. It helps with retrieval and classification, but cannot learn nonlinear functions.

## 4. Conclusion

### 4.1 Key Findings

1. **Fatigue mechanism IS functional** (+17% improvement over no fatigue)
2. **Linear decay (0.99) is correct** — aggressive decay (0.5) destroys information
3. **The mechanism is a heuristic, not a replacement for backpropagation**
4. **It provides IDF-like weighting**, not gradient-based learning

### 4.2 Recommendation

**Keep the fatigue mechanism with linear decay (0.99).** Do not increase aggressiveness. The mechanism is valuable for its intended purpose (IDF weighting), but should not be expected to do more.

### 4.3 Verdict

**PARTIAL PASS — Mechanism works for IDF weighting, but is not a backpropagation replacement.**

---

**Status:** VALIDATED  
**Key finding:** Linear decay (0.99) is correct; aggressive decay destroys information  
**Mechanism purpose:** IDF-like weighting, not gradient-based learning
