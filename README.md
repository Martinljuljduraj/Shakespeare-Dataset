# Mini GPT: Shakespeare Transformer Language Model (SelfAttentionModel4)

This project implements a scaled‑up Transformer Language Model trained on a Shakespeare dataset. It reproduces the core ideas behind GPT‑style models such as token embeddings, positional embeddings, multi‑head self‑attention, feedforward layers, residual connections, and dropout. All of which are built manually through the SelfAttentionModel4 class.
The notebook trains the model end‑to‑end and generates 5000 characters of Shakespeare‑like text, along with a training‑time measurement and a final write‑up.
---
# 📌 Project Overview
The goal of this project was to:
- Build a Transformer Language Model from scratch using PyTorch
- Scale up the architecture from earlier lecture versions
- Train it on Shakespeare text
- Generate long‑form output (5000 characters)
- Analyze training behavior and hyperparameters
- Document the debugging process and lessons learned
The final model, SelfAttentionModel4, integrates all major Transformer components and achieves significantly better training loss than the earlier lecture implementation.
---
# 🧠 Model Architecture
The model is composed of four core building blocks:
1. `Head`
Implements basic self‑attention:
-Computes queries, keys, and values
- Produces attention scores
- Applies causal masking.
3. `MultiHeadAttention`
- Runs several Head modules in parallel to allow the model to attend to multiple representation subspaces simultaneously.
4. `FeedForward`
- A two‑layer MLP that adds nonlinear processing after attention.
5. `Block`
A full Transformer block that wraps:
- Multi‑head attention
- Feedforward network
- Layer normalization
- Residual connections
Together, these components form the full SelfAttentionModel4 Transformer Language Model.
---
# 🎛️ Hyperparameters & Dropout
The project uses a global dropout hyperparameter that controls all dropout layers across the model.
Dropout helps prevent memorization by randomly masking a fraction of neurons during training.
Other key hyperparameters include:
- Embedding dimension
- Number of attention heads
- Number of Transformer layers
- Block size (context window)
- Batch size
- Learning rate
These were tuned to create a scaled‑up version of the model that trains efficiently and generates coherent text.
---
# 🐛 Debugging Journey
Two issues caused the most confusion during development:
1. `get_batch` placement
The get_batch function must be defined immediately after the hyperparameters.
Placing it later caused runtime errors when the training loop attempted to call it.
2. `estimate_loss` placement
The estimate_loss function must appear right after the model class is defined.
Otherwise, Python cannot reference the model instance correctly.
Once these were placed in the correct order, the training loop ran smoothly.
---
# ⏱️ Training Time Measurement
To track performance, the notebook uses Python’s time library to record:
- Start time
- End time
- Total training duration
This was especially useful because Colab can disconnect during long training sessions.
I had to adjust my device’s lock screen settings to prevent interruptions.
---
# 📝 Results
I trained the model on multiple output lengths (500, 2000), and this final version generates:
➡️ 5000 characters of Shakespeare‑style text
The training loss for SelfAttentionModel4 in this project is significantly better than the models which I've used on the other datasets with 500 and 2000 characters which were Bigram, Self-Attention1, Self-Attention2, and Self-Attention3, demonstrating the benefits of scaling up the architecture and tuning the hyperparameters.

# 🚀 How to Run
1. Open the notebook in Google Colab
2. Upload the Shakespeare dataset (or use the included version)
3. Run all cells in order
4. Wait for training to complete
5. Enjoy the generated text
