# Attention Is All You Need --- Reading Notes & Questions

> Personal study notes from reading **"Attention Is All You Need"
> (Vaswani et al., 2017)**.
>
> The goal of this document is not to reproduce the paper. It captures
> the questions I had while reading it and the explanations that helped
> me build an intuitive understanding of the architecture.

------------------------------------------------------------------------

## 0. Big Picture

The paper introduces the **Transformer**, a sequence-to-sequence
architecture based entirely on attention mechanisms, without recurrent
or convolutional layers.

The central motivation:

-   RNN/LSTM/GRU models process sequences sequentially.
-   This limits parallelization during training.
-   Long-range dependencies require information to travel through many
    recurrent steps.
-   The Transformer uses attention so positions can interact directly
    and computation can be highly parallelized.

### Mental model

``` text
RNN/LSTM:
token 1 → token 2 → token 3 → token 4

Transformer:
token 1 ─┐
token 2 ─┤
token 3 ─┼──→ self-attention
token 4 ─┤
```

The Transformer does **not** eliminate sequential generation: the
decoder is still autoregressive during inference. The major
parallelization advantage is especially important during training.

------------------------------------------------------------------------

# 1. Background: RNN, LSTM and GRU

## Question: What is an RNN?

An **RNN (Recurrent Neural Network)** processes a sequence one position
at a time and carries information forward using a hidden state.

Example:

``` text
word 1 → h₁
          ↓
word 2 → h₂
          ↓
word 3 → h₃
```

The main limitation is difficulty with long-range dependencies and
inherently sequential computation.

## Question: What is an LSTM?

An **LSTM (Long Short-Term Memory)** is an RNN variant that uses gates
to control what information to remember, forget, and output.

It handles long-term dependencies better than a basic RNN.

## Question: What is a GRU?

A **GRU (Gated Recurrent Unit)** is a simpler gated RNN with fewer
gates/parameters than an LSTM.

### Quick comparison

  Model   Main idea                                  Long-term dependency handling
  ------- ------------------------------------------ -------------------------------
  RNN     Hidden state carries information forward   Poorer
  LSTM    Gates control memory                       Better
  GRU     Simpler gated memory                       Better

------------------------------------------------------------------------

# 2. Recurrent vs Convolutional vs Transformer

## Question: What does "recurrent models factor computation along symbol positions" mean?

It means that an RNN aligns sequence positions with computation steps.

For:

``` text
I love cats
```

the model computes approximately:

``` text
I     → h₁
love  → h₂
cats  → h₃
```

and `h₂` depends on `h₁`, while `h₃` depends on `h₂`.

Therefore the computation cannot be fully parallelized across positions.

## Question: Why was the Transformer invented?

The main motivation was to remove the sequential bottleneck of
recurrence.

Earlier sequence-to-sequence models often looked like:

``` text
RNN/LSTM Encoder
        ↓
   Attention
        ↓
RNN/LSTM Decoder
```

The Transformer instead uses:

``` text
Self-Attention + FFN
```

through stacked encoder and decoder layers.

### Important distinction

RNN/LSTM and attention are not direct substitutes.

Earlier models could use:

``` text
RNN/LSTM + Attention
```

The Transformer replaced the recurrent mechanism with attention-based
computation.

------------------------------------------------------------------------

# 3. Seq2Seq Before the Transformer

## Question: Did encoder-decoder architectures exist before Transformers?

Yes.

Sequence-to-sequence encoder-decoder architectures were already widely
used for machine translation.

A typical earlier architecture:

``` text
Source sentence
      ↓
RNN/LSTM Encoder
      ↓
Encoder representations
      ↓
Attention
      ↓
RNN/LSTM Decoder
      ↓
Target sentence
```

Attention itself existed before the Transformer.

The major Transformer contribution was showing that a
sequence-to-sequence transduction model could rely entirely on attention
rather than sequence-aligned RNNs or convolution.

------------------------------------------------------------------------

# 4. Why Self-Attention?

## Question: What is self-attention?

Self-attention is an attention mechanism where the Queries, Keys, and
Values come from the **same sequence**.

Example:

``` text
I | love | cats
```

Each position can attend to other positions in the same sequence.

``` text
I     ↔ love ↔ cats
```

So `"cats"` can gather information from `"I"` and `"love"`.

### Mental model

**Self-attention = "I look at my own sequence."**

------------------------------------------------------------------------

# 5. Query, Key and Value

## Question: What are Q, K and V?

A useful intuition:

-   **Query (Q):** What information am I looking for?
-   **Key (K):** What information do you have / what are you relevant
    for?
-   **Value (V):** Here is the actual information I can provide.

Attention works approximately as:

1.  Take a Query.
2.  Compare it with all relevant Keys.
3.  Calculate attention scores.
4.  Convert scores into weights using softmax.
5.  Use those weights to combine the Values.

### Important memory trick

``` text
Query + Key → determine WHERE to pay attention
Value       → determines WHAT information is received
```

------------------------------------------------------------------------

# 6. Additive Attention vs Dot-Product Attention

## Question: What is additive attention?

Additive attention calculates compatibility between a Query and Key
using a small feed-forward neural network.

Conceptually:

``` text
Q → Linear ─┐
            ├→ Add → activation → score
K → Linear ─┘
```

A common form is:

``` text
score(Q,K) = vᵀ tanh(WqQ + WkK + b)
```

## Question: What is dot-product attention?

Dot-product attention uses:

``` text
Q · K
```

as the compatibility score.

The original Transformer uses **scaled dot-product attention**:

``` text
Attention(Q,K,V) =
softmax(QKᵀ / √dₖ)V
```

The scaling by `√dₖ` helps prevent large dot products from pushing
softmax into regions with very small gradients.

## Why did the Transformer use dot-product attention?

It can be implemented efficiently with matrix multiplication, which is
highly optimized on GPUs.

------------------------------------------------------------------------

# 7. Multi-Head Attention

## Question: What does "multi-head" mean?

Multi-head attention means performing several attention operations in
parallel, where each head uses different learned projections of Q, K and
V.

For the original Transformer:

``` text
d_model = 512
number of heads = 8
d_k = d_v = 64
```

because:

``` text
8 × 64 = 512
```

## Question: Does each head simply take a fixed 64-dimensional slice of the 512 dimensions?

No.

Each head has its own learned projection matrices:

``` text
Qᵢ = XWᵢᴽ
Kᵢ = XWᵢᴷ
Vᵢ = XWᵢⱽ
```

These project the 512-dimensional representation into a 64-dimensional
learned subspace.

Therefore, heads are not simply "dimensions 1--64", "65--128", etc.

## Question: Why do we need multiple heads?

Different heads can learn to focus on different relationships or
representation subspaces.

For example, in:

``` text
“The animal didn't cross the street because it was tired.”
```

one head might learn a relationship between `"it"` and `"animal"`, while
another might focus on a different syntactic or semantic relationship.

The roles are **learned**, not manually assigned.

The paper also reports that many heads appear to learn syntactic or
semantic behavior.

## What happens after the heads?

Each head produces a 64-dimensional output:

``` text
Head 1 → 64
Head 2 → 64
...
Head 8 → 64
```

They are concatenated:

``` text
8 × 64 = 512
```

Then a learned output projection `W₀` maps the concatenated result back
to 512 dimensions.

``` text
Concat(head₁,...,head₈) → W₀ → final 512-d representation
```

`W₀` is not another attention operation. It is simply a learned linear
projection that mixes information from the heads.

### Mental model

``` text
512-d representation
        ↓
8 learned projections
        ↓
8 attention heads
        ↓
8 × 64-d outputs
        ↓
concatenate
        ↓
512-d
        ↓
W₀
        ↓
final representation
```

------------------------------------------------------------------------

# 8. Encoder Input: Embeddings and Positional Encoding

## Question: What is `d_model`?

`d_model` is the dimensionality of the representation at each token
position throughout the Transformer.

In the original Transformer:

``` text
d_model = 512
```

Example:

``` text
"I"     → 512-d vector
"love"  → 512-d vector
"cats"  → 512-d vector
```

## Question: What is the input pipeline?

For:

``` text
I love cats
```

the rough pipeline is:

``` text
Raw text
   ↓
Tokenization
   ↓
Token IDs
   ↓
Embedding lookup
   ↓
512-d token embeddings
   ↓
× √d_model
   ↓
Add positional encoding
   ↓
Encoder layers
```

## Question: Why do we need positional encoding?

Self-attention by itself does not inherently encode the order of tokens.

Without positional information, the model would have difficulty
distinguishing:

``` text
I love cats
```

from:

``` text
cats love I
```

The original Transformer adds a positional encoding vector to each token
embedding.

For example:

``` text
"I"     → embedding + position 1
"love"  → embedding + position 2
"cats"  → embedding + position 3
```

The paper uses fixed sinusoidal positional encodings.

### Important distinction: embedding vs encoding

**Embedding** is a learned vector representation of an item.

**Encoding** is a broader concept: representing information in another
form.

Do not assume:

``` text
embedding = learned
encoding = fixed
```

Positional encodings can also be learned. The original paper explicitly
experimented with learned positional embeddings and obtained nearly
identical results to the sinusoidal version.

------------------------------------------------------------------------

# 9. Position-Wise Feed-Forward Network

## Question: What does "position-wise FFN" mean?

The same feed-forward network is applied **independently to every token
position**.

Example:

``` text
"I"    → FFN → output₁
"love" → FFN → output₂
"cats" → FFN → output₃
```

There is **one shared FFN**, not a separate FFN with separate weights
for every token.

The outputs differ because the input vectors differ.

## Does the FFN mix information between tokens?

No.

The FFN operates independently on each position.

Token-to-token communication happens through **self-attention**.

### Mental model

``` text
Self-attention = communication
FFN            = processing/transformation
```

Example:

``` text
“I love cats”

Attention:
“cats” gathers useful information from “I” and “love”.

FFN:
processes the resulting contextualized representation of “cats”.
```

## What is the original Transformer FFN?

``` text
d_model = 512
        ↓
d_ff = 2048
        ↓
d_model = 512
```

The paper defines:

``` text
FFN(x) = max(0, xW₁ + b₁)W₂ + b₂
```

## Why one FFN and one attention sub-layer per Transformer layer?

There is no fundamental law saying exactly one is required.

It is an architectural choice.

Instead of:

``` text
Attention → Attention → Attention → FFN → FFN
```

the original architecture uses repeated layers:

``` text
Layer 1: Attention → FFN
Layer 2: Attention → FFN
Layer 3: Attention → FFN
...
```

Each layer operates on increasingly refined representations.

### Mental model

``` text
COMMUNICATE → PROCESS
      ↓
COMMUNICATE → PROCESS
      ↓
COMMUNICATE → PROCESS
```

This provides depth.

------------------------------------------------------------------------

# 10. Encoder and Decoder Architecture

## Encoder

The original encoder has **6 identical layers**.

Each layer:

``` text
Multi-Head Self-Attention
        ↓
Residual + LayerNorm
        ↓
Position-wise FFN
        ↓
Residual + LayerNorm
```

## Decoder

The original decoder also has **6 layers**.

Each layer:

``` text
Masked Multi-Head Self-Attention
        ↓
Residual + LayerNorm
        ↓
Encoder-Decoder / Cross-Attention
        ↓
Residual + LayerNorm
        ↓
Position-wise FFN
        ↓
Residual + LayerNorm
```

### Key difference

Encoder:

``` text
Self-Attention → FFN
```

Decoder:

``` text
Masked Self-Attention → Cross-Attention → FFN
```

------------------------------------------------------------------------

# 11. What is the Decoder Input?

## Question: What does "Outputs (shifted right)" mean?

It does **not** mean encoder output.

It means the **target sequence shifted one position to the right**.

Suppose:

``` text
Target:
J'aime les chats <EOS>
```

The decoder receives:

``` text
<BOS> J'aime les chats
```

and is trained to predict:

``` text
J'aime les chats <EOS>
```

So:

``` text
<BOS>              → J'aime
<BOS> J'aime       → les
<BOS> J'aime les   → chats
<BOS> J'aime les chats → <EOS>
```

## Why do we know the target during training?

Because training data contains source-target pairs.

Example:

``` text
Source:
I love cats

Target:
J'aime les chats <EOS>
```

Therefore, during training we can provide the known target shifted
right.

This is often called **teacher forcing**.

## What happens during inference?

The target is unknown.

The decoder starts with:

``` text
<BOS>
```

then generates:

``` text
J'aime
```

then uses:

``` text
<BOS> J'aime
```

to generate:

``` text
les
```

then:

``` text
<BOS> J'aime les
```

to generate:

``` text
chats
```

and so on until `<EOS>`.

### Critical distinction

``` text
Training:
target known → shifted-right target → parallel computation

Inference:
target unknown → generate one token → feed it back → generate next token
```

This is why the Transformer can be trained in parallel but still
generates autoregressively.

------------------------------------------------------------------------

# 12. What is BOS?

**BOS = Beginning Of Sequence.**

It is a special token that tells the decoder to start generating.

Example:

``` text
<BOS> → Ich → liebe → Katzen → <EOS>
```

## What is EOS?

**EOS = End Of Sequence.**

It tells the decoder that the generated sequence is complete.

------------------------------------------------------------------------

# 13. Masked Self-Attention in the Decoder

## Question: Why does the decoder need masking?

During training, the entire target sequence is available.

Without masking, when predicting:

``` text
les
```

the decoder could look at future tokens such as:

``` text
chats
```

That would be cheating.

Therefore, decoder self-attention masks future positions.

For:

``` text
<BOS> J'aime les chats
```

the model can see:

``` text
<BOS> → itself
J'aime → BOS, J'aime
les → BOS, J'aime, les
chats → BOS, J'aime, les, chats
```

but cannot see tokens to the right.

This preserves the autoregressive property.

------------------------------------------------------------------------

# 14. Encoder-Decoder Attention / Cross-Attention

## Question: What is encoder-decoder attention?

It is attention where:

``` text
Q → decoder
K → encoder
V → encoder
```

The encoder output is sometimes called the decoder's **memory**.

Example:

``` text
Source:
I love cats

Encoder output:
E₁ E₂ E₃
```

These become:

``` text
E₁ → K₁, V₁
E₂ → K₂, V₂
E₃ → K₃, V₃
```

The decoder supplies the Query.

## Why is cross-attention needed?

While generating a target token, the decoder needs access to the source
sentence.

Example:

``` text
English:
I love cats

German:
Ich liebe Katzen
```

While generating `"Katzen"`, the decoder can attend to all source
representations:

``` text
I | love | cats
```

with different attention weights.

### Mental model

Self-attention:

> "I look at my own sequence."

Cross-attention:

> "I am the decoder, and I look at the encoder's representation of the
> source sequence."

------------------------------------------------------------------------

# 15. What is the Encoder Output Actually Useful For?

The encoder produces one contextualized vector per input position.

Example:

``` text
I      → E₁
love   → E₂
cats   → E₃
```

These are not simply the original embeddings anymore.

Because of encoder self-attention, each representation has information
influenced by the surrounding context.

For example:

``` text
Before encoder:
cats → representation of “cats”

After encoder:
cats → representation of “cats” in the context of “I love cats”
```

The encoder output is not one single vector representing the entire
sentence.

Instead, it is a sequence of contextualized vectors.

In the original Transformer, the primary purpose of these vectors is to
serve as the **Keys and Values** for decoder cross-attention.

The same general idea of contextual representations later became useful
in encoder-only models such as BERT for tasks such as classification and
question answering.

------------------------------------------------------------------------

# 16. The Three Uses of Multi-Head Attention

The Transformer uses multi-head attention in three ways:

### 1. Encoder self-attention

``` text
Q → encoder
K → encoder
V → encoder
```

Every encoder position can attend to every encoder position.

### 2. Decoder self-attention

``` text
Q → decoder
K → decoder
V → decoder
```

but future positions are masked.

### 3. Encoder-decoder attention

``` text
Q → decoder
K → encoder
V → encoder
```

The decoder uses source information from the encoder.

### One-line memory trick

``` text
Encoder self-attention:
“I look at myself.”

Decoder self-attention:
“I look at my previous outputs.”

Cross-attention:
“I look at the encoder.”
```

------------------------------------------------------------------------

# 17. Table 1 --- Complexity and Path Length

The paper compares:

-   Self-attention
-   Recurrent layers
-   Convolutional layers
-   Restricted self-attention

The important variables are:

``` text
n = sequence length
d = representation dimension
k = convolution kernel size
r = restricted-attention neighborhood size
```

## Self-Attention: O(n²d)

Why?

There are approximately:

``` text
n × n = n²
```

Query-Key comparisons.

Each dot product works over `d` dimensions.

Therefore:

``` text
n² × d = O(n²d)
```

## Recurrent: O(nd²)

At each of `n` positions, recurrent computation involves approximately
`d × d` transformations.

Therefore:

``` text
n × d² = O(nd²)
```

## Convolutional: O(knd²)

Each of `n` positions looks at approximately `k` neighboring positions.

Therefore:

``` text
n × k × d² = O(knd²)
```

### The important comparison

  -------------------------------------------------------------------------
  Architecture             Complexity         Sequential       Maximum path
                                              operations             length
  ---------------- ------------------ ------------------ ------------------
  Self-attention               O(n²d)               O(1)               O(1)

  Recurrent                    O(nd²)               O(n)               O(n)

  Convolutional               O(knd²)               O(1)          O(logₖ n)

  Restricted                   O(rnd)               O(1)             O(n/r)
  self-attention                                         
  -------------------------------------------------------------------------

### How to remember the formulas

Do not memorize them blindly.

Ask:

**What is being repeated?**

Self-attention:

``` text
n² token pairs × d work per pair
= O(n²d)
```

RNN:

``` text
n tokens × d² work per token
= O(nd²)
```

CNN:

``` text
n positions × k neighbors × d²
= O(knd²)
```

## Why is O(1) path length important?

In self-attention, token 1 can directly interact with token 100:

``` text
token 1 ─────────────────→ token 100
```

In an RNN:

``` text
token 1 → token 2 → ... → token 100
```

Shorter paths make long-range dependencies easier to learn.

------------------------------------------------------------------------

# 18. BPE and Word-Piece Vocabulary

## Question: What is Byte Pair Encoding (BPE)?

BPE is a subword tokenization algorithm that builds reusable subword
tokens by merging frequent symbol pairs.

Example:

``` text
unhappiness
```

might become:

``` text
un | happi | ness
```

The exact split depends on what the tokenizer learned.

### Why use BPE?

It provides a compromise between word-level and character-level
tokenization.

``` text
Word-level:
shorter sequence, huge vocabulary, rare-word problem

Character-level:
small vocabulary, very long sequences

BPE:
moderate vocabulary + moderate sequence length
```

### Transformer pipeline

``` text
Raw text
   ↓
BPE tokenizer
   ↓
Token IDs
   ↓
Embedding lookup
   ↓
Positional encoding
   ↓
Transformer
```

------------------------------------------------------------------------

## Question: What is a word-piece vocabulary?

A word-piece vocabulary contains subword tokens rather than only
complete words.

For example:

``` text
playing → play + ing
```

A vocabulary of 32,000 word pieces means:

> There are 32,000 possible token types/pieces.

It does **not** mean there are only 32,000 complete words.

### Paper example

For WMT 2014 English-French, the paper used a dataset of about 36M
sentences and split tokens into a 32,000 word-piece vocabulary.

For English-German, it used BPE with a shared source-target vocabulary
of about 37,000 tokens.

------------------------------------------------------------------------

# 19. BLEU Score

## Question: What is BLEU?

**BLEU (Bilingual Evaluation Understudy)** is an automatic metric used
to evaluate machine translation.

The basic intuition:

> Compare the machine-generated translation with one or more human
> reference translations and measure how much their word/subword
> sequences overlap.

It uses **n-gram precision**.

Examples:

``` text
1-gram = individual tokens
2-gram = pairs of tokens
3-gram = triples
4-gram = four-token sequences
```

Suppose the reference is:

``` text
I love cats
```

and the model produces:

``` text
I love dogs
```

The 1-grams:

``` text
I
love
dogs
```

have overlap with the reference:

``` text
I
love
cats
```

So two of the three unigram tokens match.

BLEU also checks longer n-grams, which makes it more sensitive to
whether the generated phrase structure resembles the reference.

## What is the brevity penalty?

A system could cheat by generating very short outputs containing only
highly likely words.

For example:

Reference:

``` text
I really love cats
```

Prediction:

``` text
I
```

The overlap might look good for the one word, but the translation is
obviously incomplete.

BLEU therefore applies a **brevity penalty** when the candidate
translation is shorter than the reference.

### BLEU intuition

``` text
n-gram overlap
      +
brevity penalty
      ↓
BLEU score
```

## Why does the paper show BLEU = 28.4 when BLEU is sometimes described as 0--1?

Both conventions exist.

The underlying BLEU score is often expressed between:

``` text
0 and 1
```

but benchmark papers commonly multiply it by 100 and report:

``` text
0–100
```

Therefore:

``` text
0.284 = 28.4 BLEU
```

So the Transformer's 28.4 score is the same underlying scale as 0.284,
just multiplied by 100.

------------------------------------------------------------------------

# 20. What Does "Including Ensembles" Mean?

The paper says the Transformer achieved:

``` text
28.4 BLEU
```

and improved over previous best results, **including ensembles**, by
more than 2 BLEU.

An **ensemble** means combining predictions from multiple independently
trained models.

For example:

``` text
Model A → prediction probabilities
Model B → prediction probabilities
Model C → prediction probabilities
              ↓
        combine predictions
              ↓
        final prediction
```

So an ensemble is stronger than a single model in many cases because
multiple models contribute to the final decision.

The Transformer paper was saying that its **single Transformer model**
beat previous reported systems, even when those previous results used
ensembles.

------------------------------------------------------------------------

# 21. P100 GPUs

## Question: What is a P100 GPU? What does P mean?

**NVIDIA P100** is a GPU model based on NVIDIA's Pascal architecture,
commonly used for deep-learning workloads around the time the paper was
published.

The "P" is part of NVIDIA's product/model naming; it does not mean a
special Transformer operation.

The paper trained on:

``` text
8 NVIDIA P100 GPUs
```

and reported that the base model could be trained in about 12 hours.

------------------------------------------------------------------------

# 22. Optimizer: Adam

## Question: What is an optimizer?

The optimizer uses gradients from backpropagation to update model
parameters so that the loss decreases.

``` text
Prediction
    ↓
Loss
    ↓
Backpropagation
    ↓
Gradients
    ↓
Optimizer
    ↓
Updated parameters
```

## Question: What is Adam?

Adam stands for **Adaptive Moment Estimation**.

It is an optimization algorithm that keeps running estimates of:

-   the gradients
-   the squared gradients

and uses them to adapt parameter updates.

The Transformer paper used:

``` text
β₁ = 0.9
β₂ = 0.98
ε = 10⁻⁹
```

`β₁` controls the moving average of gradients.

`β₂` controls the moving average of squared gradients.

`ε` provides numerical stability.

------------------------------------------------------------------------

# 23. Learning Rate Warm-up

The Transformer did not use a constant learning rate.

It used:

``` text
lrate =
d_model⁻⁰·⁵ ×
min(
    step_num⁻⁰·⁵,
    step_num × warmup_steps⁻¹·⁵
)
```

with:

``` text
warmup_steps = 4000
```

## What is warm-up?

For the first 4000 training steps, the learning rate increases linearly.

Conceptually:

``` text
Learning rate
     ↑
     │       /
     │      /
     │     /
     │    /
     │   /
     │  /
     └──────────────→ steps
            4000
```

After 4000 steps, it decreases approximately as:

``` text
1 / √step
```

So:

``` text
First 4000 steps:
LR increases

After 4000:
LR decreases gradually
```

## Why use warm-up?

At the beginning of training, parameters are poorly optimized. Starting
with a large learning rate can make training unstable.

Warm-up lets the model begin with small updates and gradually increase
them.

### Mental model

``` text
Start small
    ↓
Stabilize training
    ↓
Increase learning rate
    ↓
After 4000 steps
    ↓
Gradually decrease learning rate
```

### Important distinction

``` text
Adam              = optimizer
Learning rate     = size of parameter update
LR schedule       = how learning rate changes over training
Warm-up           = initial increasing phase of the LR schedule
```

------------------------------------------------------------------------

# 24. Beam Search

## Question: What is beam search?

Beam search is a decoding strategy that keeps several promising partial
sequences instead of committing to only the single best next token.

Greedy decoding:

``` text
choose best token
      ↓
choose best token
      ↓
choose best token
```

Beam search:

``` text
keep several candidates
        ↓
expand candidates
        ↓
keep best candidates
        ↓
repeat
        ↓
best complete sequence
```

The Transformer paper used beam search for translation.

For example, a beam size of 4 means several candidate translations are
maintained during decoding.

------------------------------------------------------------------------

# 25. Checkpoints and Checkpoint Averaging

## Question: What is a checkpoint?

A checkpoint is a saved copy of the model's parameters at a particular
point during training.

``` text
training
  ↓
checkpoint 1
  ↓
checkpoint 2
  ↓
checkpoint 3
```

## What is checkpoint averaging?

Take multiple saved checkpoints and average their corresponding model
parameters.

``` text
Checkpoint A
Checkpoint B
Checkpoint C
      ↓
average parameters
      ↓
final model
```

Checkpoint averaging is separate from the Transformer architecture.

### Important paper detail

The paper's final translation results actually used checkpoint
averaging:

-   Base models: average of the last 5 checkpoints.
-   Big models: average of the last 20 checkpoints.

However, when the authors evaluated the **architecture variations in
Table 3**, they used beam search but **no checkpoint averaging**.

This distinction matters because the phrase "no checkpoint averaging"
appears specifically in the model-variation experiment section.

------------------------------------------------------------------------

# 26. Autoregressive Generation

## Question: What does autoregressive mean?

A model is autoregressive when it uses previously generated tokens to
predict the next token.

Example:

``` text
<BOS>
   ↓
Ich
   ↓
<BOS> Ich
   ↓
liebe
   ↓
<BOS> Ich liebe
   ↓
Katzen
   ↓
<EOS>
```

The newly generated token becomes part of the input for the next
prediction.

## Is the encoder autoregressive?

No.

The encoder can process all input positions together.

## Is the decoder autoregressive?

Yes, during generation/inference.

This distinction is essential:

``` text
Encoder:
parallel processing

Decoder training:
parallel positions using masking

Decoder inference:
sequential generation
```

------------------------------------------------------------------------

# 27. Textual Entailment

## Question: What is textual entailment?

Textual entailment is a task where a model determines the relationship
between two pieces of text.

Example:

``` text
Premise:
A dog is running in the park.

Hypothesis:
An animal is moving outdoors.
```

The hypothesis is **entailed** by the premise.

Another example:

``` text
Premise:
A dog is running in the park.

Hypothesis:
The dog is sleeping.
```

This is not entailed.

The paper mentions self-attention had already been used successfully for
tasks including reading comprehension, abstractive summarization,
textual entailment, and sentence representation learning.

------------------------------------------------------------------------

# 28. Final Mental Model of the Original Transformer

For the original translation task:

``` text
                SOURCE
                  │
                  ↓
            Tokenization
                  │
                  ↓
             Embeddings
                  │
                  +
                  │
        Positional Encoding
                  │
                  ↓
        ┌──────────────────┐
        │     ENCODER      │
        │                  │
        │ Self-Attention   │
        │       ↓          │
        │      FFN         │
        │       ↓          │
        │      ...         │
        │       ↓          │
        │  6 layers total  │
        └────────┬─────────┘
                 │
          Encoder output
          (contextualized
             vectors)
                 │
           K, V for decoder
                 │
                 ↓
        ┌──────────────────┐
        │     DECODER      │
        │                  │
        │ Masked Self-Attn │ ← previous target tokens
        │       ↓          │
        │ Cross-Attention  │ ← encoder K,V
        │       ↓          │
        │      FFN         │
        │       ↓          │
        │  6 layers total  │
        └────────┬─────────┘
                 │
                 ↓
          Linear + Softmax
                 │
                 ↓
        Next-token probability
                 │
                 ↓
            Generated token
                 │
                 └──────→ next decoder step
```

### The most important conceptual summary

``` text
Tokenization
    ↓
Embeddings + positional information
    ↓
ENCODER
    ↓
Self-attention = tokens communicate
    ↓
FFN = each token is independently transformed
    ↓
Contextualized encoder representations
    ↓
DECODER
    ↓
Masked self-attention = look at previous target tokens
    ↓
Cross-attention = look at encoder/source representations
    ↓
FFN = transform representation
    ↓
Linear + Softmax
    ↓
Predict next token
```

------------------------------------------------------------------------

# 29. What I Should Be Able to Explain After Reading This

If I understand the paper well, I should be able to answer:

1.  Why did the authors want to remove recurrence?
2.  Why can self-attention be parallelized?
3.  Why does self-attention have O(n²d) complexity?
4.  What are Query, Key and Value?
5.  Why do we scale QKᵀ by √dₖ?
6.  What is the difference between self-attention and cross-attention?
7.  Why does the decoder use masked self-attention?
8.  What does "shifted right" mean?
9.  Why is the decoder autoregressive during inference?
10. What exactly does the encoder output represent?
11. Why do we need positional encoding?
12. Why does the Transformer use multiple attention heads?
13. Why is the FFN applied independently to each position?
14. Why are multiple Transformer layers stacked?
15. What do O(n²d), O(nd²), and O(knd²) mean?
16. What is BPE / a word-piece vocabulary?
17. What does BLEU measure?
18. Why can BLEU be reported as 28.4 instead of 0.284?
19. What are beam search and checkpoint averaging?
20. What is Adam and what is learning-rate warm-up?

------------------------------------------------------------------------

# 30. One-Sentence Memory Anchors

**Transformer:** Replace recurrence with attention to enable parallel
computation and shorter paths between positions.

**Self-attention:** Each token can gather information from other tokens
in the same sequence.

**Cross-attention:** The decoder uses its Queries to retrieve
information from encoder representations through their Keys and Values.

**Query:** What am I looking for?

**Key:** What information do you have?

**Value:** What actual information can I provide?

**Multi-head attention:** Perform attention in multiple learned
representation subspaces simultaneously.

**FFN:** Independently transform each token's contextualized
representation.

**Positional encoding:** Tell the Transformer where each token occurs
because attention itself does not inherently encode order.

**BOS:** Start generating.

**EOS:** Stop generating.

**Autoregressive:** Previous generated tokens are used to predict the
next token.

**BLEU:** Measures n-gram overlap with reference translations, with a
penalty for overly short outputs.

**Adam:** Optimizer that adapts parameter updates using running
statistics of gradients.

**Warm-up:** Start with a small learning rate, increase it initially,
then decay it.

**Beam search:** Keep multiple promising candidate sequences during
decoding.

**Checkpoint averaging:** Average parameters from several saved model
checkpoints.

------------------------------------------------------------------------

## Source

Vaswani et al., **"Attention Is All You Need"**, NeurIPS 2017.

These notes are intentionally written as a learning companion to the
paper, with emphasis on the questions and intuitions that came up during
the reading process.
