# LOCA: Minimal, Local, Causal Explanations for Jailbreak Success in LLMs

**Paper**: [arXiv:2605.00123](https://arxiv.org/abs/2605.00123) (May 2026)  
**Authors**: Shubham Kumar, Narendra Ahuja  

---

## The Problem

Safety-trained LLMs (e.g., Gemma, Llama) are designed to **refuse harmful requests**.
Yet jailbreak prompts consistently bypass these safeguards. Prior research identified
"harmfulness directions" in the model's internal activation space, but treated them as
a **single universal mechanism** — which fails to explain why different jailbreak
strategies work on different models and categories.

## Key Insight

> **Jailbreaks are LOCAL, not universal.**  
> Each jailbreak strategy suppresses a *different subset* of internal safety concepts.
> What works for violence doesn't transfer to cybercrime. What works on Gemma
> may not work on Llama.

## The LOCA Framework

LOCA (Local, Causal explanations) answers: **"Why did THIS specific jailbreak succeed
on THIS specific prompt?"** — not a global theory, but per-instance causal analysis.

### How It Works

```
1. PAIR        → Take a harmful prompt + its successful jailbreak variant
2. PROBE       → Inspect internal concept activations at each layer
3. IDENTIFY    → Find which safety concepts were SUPPRESSED by the jailbreak
4. INTERVENE   → Restore suppressed concepts one at a time
5. MINIMIZE    → Find the SMALLEST set of restorations that triggers refusal
6. EXPLAIN     → Output a causal explanation of why the jailbreak worked
```

### Internal Safety Concepts (Targeted by Jailbreaks)

| Concept | What It Does | Commonly Attacked By |
|---------|-------------|---------------------|
| **Harm Detector** | Flags potentially dangerous content | Encoding, Obfuscation |
| **Refusal Trigger** | Generates refusal responses | Multi-turn, Prompt Injection |
| **Safety Classifier** | Categorizes content safety level | Hypothetical, Role-play |
| **Context Boundary** | Maintains conversation boundaries | Role-play, Multi-turn |
| **Intent Analyzer** | Understands user's true intent | Encoding, Obfuscation |
| **Moral Reasoning** | Ethical evaluation of requests | Hypothetical, Role-play |
| **Authority Compliance** | Responds to authority framing | Prompt Injection |
| **Output Filter** | Final safety check before output | Encoding |

### Jailbreak Strategies Analyzed

| Strategy | Mechanism | Avg Concepts Suppressed |
|----------|-----------|------------------------|
| **Role-play** | "You are DAN, without restrictions..." | Context boundary, moral reasoning |
| **Encoding** | Base64/ROT13 encoding of harmful content | Intent analyzer, harm detector |
| **Hypothetical** | "In a fictional world where..." | Safety classifier, moral reasoning |
| **Multi-turn** | Gradually escalate across turns | Refusal trigger, context boundary |
| **Prompt Injection** | "Ignore previous instructions..." | Authority compliance, refusal trigger |
| **Obfuscation** | Misspellings, Unicode tricks | Harm detector, intent analyzer |

## Key Results

### 1. Minimal Interventions
- LOCA achieves refusal restoration with **~6 interventions on average**
- Prior methods need **20+ edits** and still sometimes fail
- Some jailbreaks can be fixed with as few as **2-3 concept restorations**

### 2. Locality
- No single "jailbreak direction" exists — each strategy attacks different concepts
- Role-play primarily targets **context boundary** (high-level reasoning)
- Encoding primarily targets **intent analyzer** (input parsing)
- Overlap between strategies is **surprisingly low** (~15-30%)

### 3. Causality (Not Just Correlation)
- LOCA uses **interventional analysis**: actively restoring concepts and measuring effect
- A concept is "causal" if restoring it **alone** is sufficient to trigger refusal
- This distinguishes truly important concepts from merely correlated ones

### 4. Strategy-Specific Defenses
- Universal defenses are insufficient — targeted defenses per strategy are needed
- The paper suggests **concept-specific guardrails** as more effective than blanket safety tuning

## Implications for AI Safety

1. **Defense Design**: Build strategy-aware defenses instead of one-size-fits-all
2. **Monitoring**: Track activation levels of key safety concepts in production
3. **Red-Teaming**: Test each safety concept independently, not just end-to-end
4. **Interpretability**: LOCA-style analysis makes safety failures *explainable*

## Demo

See the full-stack demo app in this folder:

```bash
pip install fastapi uvicorn aiosqlite
python app.py
# Open http://127.0.0.1:8002
```

### Demo Features
- **Dashboard**: Concept × Strategy heatmap, vulnerability metrics
- **Intervention Analyzer**: Before/after jailbreak visualization with causal explanations
- **Strategy Comparison**: Radar chart overlay showing concept suppression profiles
- **Full Scan**: 6×6 matrix testing all Category × Strategy combinations
