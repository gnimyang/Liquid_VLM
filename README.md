# Liquid VLM

One-layer dynamic vision-language model for replacing depth with temporal evolution.

This repository implements a mainstream-style VLM skeleton while enforcing the central hypothesis from the Word draft:

- the visual core is fixed to one block,
- the language/fusion core is fixed to one block,
- effective computation depth comes from repeated temporal refinement rather than stacked Transformer depth.

In other words, this project does **not** try to build a standard deep ViT plus deep LLM. It tries to keep the outer VLM recipe familiar while making the inner semantic computation rely on dynamic evolution.

## Method Hypothesis

The design target is:

1. A standard VLM usually gains capacity by stacking many visual and language Transformer layers.
2. Here, structural depth is explicitly restricted.
3. A single dynamic block is reused for multiple refinement steps.
4. The block is not static during reuse, because its internal linear operators are replaced by CfC-style liquid layers.
5. Therefore, temporal evolution provides effective computation depth.

The intended interpretation is:

- structural depth: `1`
- effective depth: approximately controlled by refinement steps

This is the implementation-level meaning of "replace depth with temporal evolution."

## Architecture

The overall pipeline still follows the common VLM recipe:

```text
image -> patch embedding -> one-layer dynamic vision core -> projector -> visual tokens
text -> tokenizer -> token embeddings
visual tokens + text tokens -> one-layer dynamic decoder core -> autoregressive text
```

The two dynamic cores are:

- `vision_encoder.py`: one dynamic visual block with repeated refinement
- `decoder.py`: one causal decoder block with repeated refinement

Both use CfC-style liquid projections internally.

## System View

```mermaid
flowchart LR
    I["Image"] --> P["Patch Embedding"]
    P --> VE["One-Layer Dynamic Vision Encoder"]
    VE --> PJ["Visual Projector"]
    PJ --> VT["Visual Tokens"]

    T["Text Prompt"] --> TK["Tokenizer / Text Embedding"]
    TK --> TT["Text Tokens"]

    VT --> CAT["Concatenate Visual + Text Tokens"]
    TT --> CAT
    CAT --> DEC["One-Layer Dynamic Causal Decoder"]
    DEC --> LM["LM Head"]
    LM --> O["Autoregressive Text Output"]
```

This matches the mainstream VLM recipe:

- image encoder
- visual-to-language projector
- decoder-only language model

The difference is that both the visual core and the decoder core are fixed to one dynamic block and rely on temporal refinement instead of deep block stacking.

## Standard VLM vs Ours

```mermaid
flowchart LR
    subgraph S["Standard Deep VLM"]
        SI["Image"] --> SVE["Deep Vision Encoder\nmany Transformer blocks"]
        ST["Text"] --> STE["Token Embedding"]
        SVE --> SP["Projector"]
        SP --> SC["Concat"]
        STE --> SC
        SC --> SD["Deep Decoder-Only LLM\nmany Transformer blocks"]
        SD --> SO["Text Output"]
    end

    subgraph O["Our One-Layer Dynamic VLM"]
        OI["Image"] --> OVE["One Dynamic Vision Block\nrepeat N_v refinement steps"]
        OT["Text"] --> OTE["Token Embedding"]
        OVE --> OP["Projector"]
        OP --> OC["Concat"]
        OTE --> OC
        OC --> OD["One Dynamic Decoder Block\nrepeat N_l refinement steps"]
        OD --> OO["Text Output"]
    end
```

This is the intended comparison target:

- standard VLMs increase capacity through many stacked blocks
- our model keeps one block per core and increases effective depth through temporal refinement

## LLM-Style Decoder Comparison

```mermaid
flowchart TB
    subgraph L1["Standard Decoder-Only Transformer Block"]
        A1["Input"] --> B1["LayerNorm"]
        B1 --> C1["Masked Self-Attention\nQ/K/V/O are static linear"]
        C1 --> D1["Residual Add"]
        D1 --> E1["LayerNorm"]
        E1 --> F1["FFN\n2 static linear layers"]
        F1 --> G1["Residual Add"]
        G1 --> H1["Next Stacked Block"]
    end

    subgraph L2["Our Dynamic Decoder Block"]
        A2["Input"] --> B2["LayerNorm"]
        B2 --> C2["Masked Self-Attention\nQ/K/V/O are liquid CfC projections"]
        C2 --> D2["Gated Residual Add"]
        D2 --> E2["LayerNorm"]
        E2 --> F2["FFN\n2 liquid CfC projections"]
        F2 --> G2["Gated Residual Add"]
        G2 --> R2{"Refinement < N_l ?"}
        R2 -- "Yes" --> B2
        R2 -- "No" --> H2["Output"]
    end
```

## Transformer-Style Dynamic Block View

```mermaid
flowchart TD
    X["Input Tokens"] --> N1["LayerNorm"]
    N1 --> A["Multi-Head Self-Attention"]
    A --> R1["Gated Residual Add"]
    X --> R1
    R1 --> N2["LayerNorm"]
    N2 --> F["FFN"]
    F --> R2["Gated Residual Add"]
    R1 --> R2
    R2 --> K{"Refinement Step < N ?"}
    K -- "Yes" --> N1
    K -- "No" --> Y["Output Tokens"]
```

This is intentionally close to a standard Transformer block:

- `LayerNorm -> Attention -> Residual`
- `LayerNorm -> FFN -> Residual`

The difference is that the same block is reused across refinement steps, and the internal projections are liquidized.

## Attention Submodule View

```mermaid
flowchart LR
    X["Input Token States X"] --> Q["Liquid Q Projection"]
    X --> K["Liquid K Projection"]
    X --> V["Liquid V Projection"]
    Q --> A["Scaled Dot-Product Attention"]
    K --> A
    V --> A
    A --> O["Liquid Output Projection"]
    O --> Y["Attention Output"]
```

In the attention submodule, the standard Transformer projections
`Wq, Wk, Wv, Wo` are all replaced with CfC-style liquid projections.

## FFN Submodule View

```mermaid
flowchart LR
    X["Input Token States X"] --> U["Liquid First FFN Projection"]
    U --> G["GELU"]
    G --> D["Dropout"]
    D --> W["Liquid Second FFN Projection"]
    W --> Y["FFN Output"]
```

In the FFN submodule, the two standard feed-forward linear mappings are also replaced with CfC-style liquid projections.

So the architecture still follows the standard Transformer decomposition:

- attention submodule
- FFN submodule

but the internal static linear operators are replaced by state-evolving operators.

## Large-Model Parameter Contrast

```mermaid
flowchart TB
    A["Our qwen-like one-layer dynamic VLM\n~2.80B params\n~5.21 GiB FP16"] --> B["Qwen2-VL / Qwen2.5-VL 72B class\n72B params\nabout 25.7x larger"]
    B --> C["Qwen3-235B-A22B total scale\n235B total params\nabout 84x larger than ours"]
    B --> D["Qwen3-235B-A22B active scale\n22B active params\nabout 7.9x larger than ours"]
```

This figure emphasizes the scale argument behind the project:

- a liquid block is individually heavier than a standard Transformer block
- but real large-family VLM/LLM systems become enormous because they stack many large blocks or use massive MoE capacity
- the one-layer dynamic design targets that regime rather than tiny-model efficiency

## Liquid Layer

The liquid component is implemented with a CfC-style closed-form update rather than explicit numerical integration.

Each liquid projection:

1. pools the current token set into an input summary,
2. combines that summary with the previous operator state,
3. produces two candidate responses and an interpolation gate,
4. updates the operator state with a closed-form interpolation,
5. uses the updated state to modulate the projection output.

This keeps the implementation much more practical than an ODE/integral solver while preserving state-dependent operator evolution.

## Repository Layout

```text
liquid_vlm/
├── README.md
├── requirements.txt
├── configs
│   ├── tiny_liquid_vlm.json
│   ├── base_liquid_vlm.json
│   ├── large_liquid_vlm.json
│   └── qwen_like_liquid_vlm.json
├── scripts
│   ├── build_vocab.py
│   ├── train_sft.py
│   └── infer.py
└── src
    └── liquid_vlm
        ├── __init__.py
        ├── config.py
        ├── data.py
        ├── decoder.py
        ├── liquid_layers.py
        ├── model.py
        ├── processor.py
        ├── tokenizer.py
        ├── vision_encoder.py
        └── projector.py
```

## Data Format

Training uses a JSONL manifest:

```json
{"image": "data/example.png", "text": "a red square"}
{"image": "data/example2.png", "text": "a blue circle"}
```

Each line is one supervised image-text pair.

## Training

Build a vocabulary:

```bash
cd /Users/nb/Documents/科研项目/one_scan/liquid_vlm
PYTHONPATH=src python scripts/build_vocab.py \
  --manifest data/train.jsonl \
  --output data/vocab.json \
  --tokenizer word \
  --min_freq 1
```

Train:

```bash
PYTHONPATH=src python scripts/train_sft.py \
  --config configs/tiny_liquid_vlm.json \
  --manifest data/train.jsonl \
  --vocab data/vocab.json \
  --output_dir runs/tiny_liquid_vlm
```

Available preset configs:

- `configs/tiny_liquid_vlm.json`
- `configs/base_liquid_vlm.json`
- `configs/large_liquid_vlm.json`
- `configs/qwen_like_liquid_vlm.json`

Example cluster-oriented launch:

```bash
PYTHONPATH=src python scripts/train_sft.py \
  --config configs/qwen_like_liquid_vlm.json \
  --manifest /path/to/train.jsonl \
  --vocab /path/to/vocab.json \
  --output_dir /path/to/runs/qwen_like_liquid_vlm
```

Inference:

```bash
PYTHONPATH=src python scripts/infer.py \
  --checkpoint runs/tiny_liquid_vlm/checkpoints/best.pt \
  --vocab data/vocab.json \
  --image data/example.png \
  --prompt "describe:"
```

## Parameter Efficiency

All numbers below use the current default config and a vocabulary size of `10000`.

### Current one-layer dynamic model

- total parameters: `6,155,520`
- visual front fixed part:
  patch embedding + vision positional embedding + final norm = `100,736`
- one dynamic visual core: `1,763,712`
- projector: `65,920`
- decoder fixed part:
  token embedding + position embedding + LM head + final norm = `2,576,640`
- one dynamic decoder core: `1,648,512`

### Fully Transformer baseline

To compare against a fully Transformer-based model, we keep the same widths and hidden sizes, but replace temporal refinement with ordinary stacked static Transformer blocks.

Under the current default config:

- visual refinement steps: `3`
- decoder refinement steps: `3`

So the matched full-Transformer baseline is interpreted as:

- `3` visual Transformer blocks
- `3` decoder Transformer blocks

with separate static parameters for each block.

Its parameter counts are:

- one standard visual Transformer block: `231,168`
- one standard decoder Transformer block: `198,272`
- full Transformer total: `4,031,616`

### Comparison Against Full Transformer

- current dynamic model total: `6,155,520`
- matched full Transformer total: `4,031,616`
- difference: `+2,123,904`
- ratio: current model is about `1.53x` the parameter count of the matched full Transformer baseline

This means:

- the current implementation is structurally shallower,
- but it is not smaller than a same-width fully Transformer baseline,
- because the current CfC-style liquid projections are substantially heavier than ordinary linear projections.

### Why This Happens

The current repository enforces:

- one visual block reused across time
- one decoder block reused across time

However, each liquid block contains extra state-evolution machinery:

- state-conditioned projections
- interpolation gates
- additional modulation layers

So structural depth is reduced, but block-level parameter cost is increased.

### Practical Interpretation

For the current codebase, the honest claim is:

- temporal evolution replaces stacked depth at the architectural level
- but this specific research implementation does not yet outperform a matched full Transformer in total parameter count

So this repository should be read as a **depth-replacement prototype**, not yet as a **minimal-parameter optimized model**.

## Interpretation

This repository is best understood as a research prototype for testing the following claim:

- a one-layer dynamic visual core and a one-layer dynamic language core can perform computation usually assigned to deeper networks by using temporal refinement

It should **not** yet be described as an optimized low-parameter production VLM.

## Notes

- This is a minimal research starter, not a production VLM stack.
- The outer VLM recipe remains familiar on purpose, so the novelty stays concentrated in the dynamic single-layer cores.
- The liquid part uses CfC-style closed-form updates, not explicit ODE solvers.
- Both visual and language cores are intentionally fixed to one block so the implementation matches the "replace depth with temporal evolution" hypothesis.
