# ============================================================
# LAB SHEET 3: DEVELOPING A TINY TRANSFORMER LANGUAGE MODEL
# Step 1: Load and Explore the Dataset
# Step 2: Preprocess the Text
# ============================================================

import os
import torch
from datasets import load_dataset

print("=" * 60)
print("TINY TRANSFORMER LANGUAGE MODEL")
print("=" * 60)


# ------------------------------------------------------------
# STEP 1: LOAD AND EXPLORE THE DATASET
# ------------------------------------------------------------

print("\nSTEP 1: Loading TinyStories dataset...")

dataset = load_dataset(
    "roneneldan/TinyStories",
    split="train[:1000]"
)

print(f"Number of stories: {len(dataset)}")

# Display sample stories
for i in range(3):
    story = dataset[i]["text"]

    print(f"\nStory {i + 1}:")
    print(story)
    print(f"Characters: {len(story)}")
    print(f"Words: {len(story.split())}")

# Dataset statistics
story_lengths = [len(story["text"]) for story in dataset]
word_lengths = [len(story["text"].split()) for story in dataset]

print("\nDataset Statistics")
print(f"Average characters: {sum(story_lengths) / len(story_lengths):.2f}")
print(f"Average words: {sum(word_lengths) / len(word_lengths):.2f}")
print(f"Shortest story: {min(story_lengths)}")
print(f"Longest story: {max(story_lengths)}")


# ------------------------------------------------------------
# STEP 2: PREPROCESS THE TEXT
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("STEP 2: CHARACTER-LEVEL TOKENIZATION")
print("=" * 60)

# Combine all stories into a single text sequence
text = "\n".join(story["text"] for story in dataset)

print(f"\nTotal characters in combined text: {len(text)}")

# Identify every unique character
chars = sorted(set(text))

# Vocabulary size
vocab_size = len(chars)

print(f"Vocabulary size: {vocab_size}")

# Create character-to-ID and ID-to-character mappings
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# Convert text into numerical IDs
def encode(text):
    return [stoi[ch] for ch in text]

# Convert numerical IDs back into text
def decode(ids):
    return "".join(itos[int(i)] for i in ids)

# Encode the complete dataset
encoded_text = encode(text)

print(f"Total encoded characters: {len(encoded_text)}")

# Test the tokenizer
sample_text = "Once upon a time"

encoded_sample = encode(sample_text)
decoded_sample = decode(encoded_sample)

print("\nTokenizer Test")
print(f"Original text: {sample_text}")
print(f"Encoded text: {encoded_sample}")
print(f"Decoded text: {decoded_sample}")

# Verify that encoding and decoding work correctly
assert decoded_sample == sample_text

print("\nStep 1 and Step 2 completed successfully!")

# ============================================================
# STEP 3: PREPARE INPUT AND TARGET SEQUENCES
# ============================================================

print("\n" + "=" * 60)
print("STEP 3: PREPARING TRAINING DATA")
print("=" * 60)

# Convert the encoded text into a PyTorch tensor
data = torch.tensor(encoded_text, dtype=torch.long)

print(f"\nEncoded data shape: {data.shape}")
print(f"Data type: {data.dtype}")

# Define the sequence length
block_size = 64

# Define the batch size
batch_size = 32

# Split the dataset into training and validation portions
split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

print(f"\nTraining characters: {len(train_data)}")
print(f"Validation characters: {len(val_data)}")

print(f"Block size: {block_size}")
print(f"Batch size: {batch_size}")


# Function to generate a batch of training examples
def get_batch(split_name):

    source = train_data if split_name == "train" else val_data

    # Randomly select starting positions
    starts = torch.randint(
        len(source) - block_size - 1,
        (batch_size,)
    )

    # Input sequences
    x = torch.stack([
        source[i:i + block_size]
        for i in starts
    ])

    # Target sequences shifted by one character
    y = torch.stack([
        source[i + 1:i + block_size + 1]
        for i in starts
    ])

    return x, y


# Generate a sample training batch
x, y = get_batch("train")

print("\nSample Batch Information")
print("-" * 40)

print("Input shape:", x.shape)
print("Target shape:", y.shape)

# Display the first input sequence and target sequence
print("\nFirst input sequence:")
print(decode(x[0].tolist()))

print("\nCorresponding target sequence:")
print(decode(y[0].tolist()))

print("\nFirst input sequence token IDs:")
print(x[0].tolist())

print("\nFirst target sequence token IDs:")
print(y[0].tolist())

print("\nStep 3 completed successfully!")

# ============================================================
# STEP 4: BUILD THE TRANSFORMER ARCHITECTURE
# ============================================================

import torch.nn as nn
import torch.nn.functional as F

print("\n" + "=" * 60)
print("STEP 4: BUILDING THE TRANSFORMER")
print("=" * 60)


class TinyTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        block_size=64,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        dropout=0.1
    ):
        super().__init__()

        # Token embeddings
        self.token_embedding = nn.Embedding(
            vocab_size,
            embed_dim
        )

        # Positional embeddings
        self.position_embedding = nn.Embedding(
            block_size,
            embed_dim
        )

        # Transformer encoder layers with causal masking
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )

        self.transformer_blocks = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Language model head
        self.lm_head = nn.Linear(
            embed_dim,
            vocab_size
        )

        self.block_size = block_size

    def forward(self, idx):

        # idx shape: (batch_size, sequence_length)
        B, T = idx.shape

        if T > self.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block size "
                f"{self.block_size}"
            )

        # Generate positional indices
        positions = torch.arange(
            T,
            device=idx.device
        )

        # Combine token and positional embeddings
        token_embeddings = self.token_embedding(idx)
        position_embeddings = self.position_embedding(positions)

        x = token_embeddings + position_embeddings

        # Causal mask: prevent looking at future characters
        mask = torch.triu(
            torch.ones(
                T,
                T,
                device=idx.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        # Transformer processing
        x = self.transformer_blocks(
            x,
            mask=mask
        )

        # Predict scores for every possible next character
        logits = self.lm_head(x)

        return logits


# Initialize the Transformer
model = TinyTransformer(
    vocab_size=vocab_size,
    block_size=block_size,
    embed_dim=64,
    num_heads=4,
    num_layers=2,
    dropout=0.1
)

# Move the model to the available device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = model.to(device)

print("\nModel initialized successfully!")
print("Device:", device)

print(
    "Number of parameters:",
    sum(p.numel() for p in model.parameters())
)

print("\nTransformer Architecture:")
print(model)

print("\nStep 4 completed successfully!")

# ============================================================
# STEP 5: INITIALIZE THE MODEL AND OPTIMIZER
# ============================================================

print("\n" + "=" * 60)
print("STEP 5: INITIALIZING TRAINING COMPONENTS")
print("=" * 60)

# Configure the learning rate
learning_rate = 0.001

# Configure the number of training epochs
num_epochs = 15

# Configure training steps per epoch
steps_per_epoch = 100

# Cross-entropy loss function
criterion = nn.CrossEntropyLoss()

# AdamW optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

# Count trainable parameters
total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nTraining configuration:")
print(f"Device: {device}")
print(f"Vocabulary size: {vocab_size}")
print(f"Block size: {block_size}")
print(f"Batch size: {batch_size}")
print(f"Learning rate: {learning_rate}")
print(f"Number of epochs: {num_epochs}")
print(f"Steps per epoch: {steps_per_epoch}")
print(f"Total training steps: {num_epochs * steps_per_epoch}")
print(f"Trainable parameters: {total_parameters:,}")

print("\nLoss function: CrossEntropyLoss")
print("Optimizer: AdamW")

print("\nStep 5 completed successfully!")

# ============================================================
# STEP 6: TRAIN THE TRANSFORMER
# ============================================================

print("\n" + "=" * 60)
print("STEP 6: TRAINING THE TRANSFORMER")
print("=" * 60)

# Store training and validation losses
train_history = []
val_history = []


@torch.no_grad()
def evaluate(split_name, num_batches=10):

    model.eval()
    losses = []

    for _ in range(num_batches):

        inputs, targets = get_batch(split_name)

        inputs = inputs.to(device)
        targets = targets.to(device)

        logits = model(inputs)

        loss = criterion(
            logits.reshape(-1, vocab_size),
            targets.reshape(-1)
        )

        losses.append(loss.item())

    model.train()

    return sum(losses) / len(losses)


# Training loop
for epoch in range(num_epochs):

    model.train()
    total_loss = 0.0

    for step in range(steps_per_epoch):

        # Get a batch of training sequences
        inputs, targets = get_batch("train")

        inputs = inputs.to(device)
        targets = targets.to(device)

        # Forward pass
        logits = model(inputs)

        # Calculate cross-entropy loss
        loss = criterion(
            logits.reshape(-1, vocab_size),
            targets.reshape(-1)
        )

        # Clear previous gradients
        optimizer.zero_grad(set_to_none=True)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        total_loss += loss.item()

    # Calculate average training loss
    average_train_loss = total_loss / steps_per_epoch

    # Evaluate on validation data
    average_val_loss = evaluate(
        "val",
        num_batches=10
    )

    # Record losses
    train_history.append(average_train_loss)
    val_history.append(average_val_loss)

    print(
        f"Epoch {epoch + 1:02d}/{num_epochs} | "
        f"Training Loss: {average_train_loss:.4f} | "
        f"Validation Loss: {average_val_loss:.4f}"
    )

print("\nStep 6 completed successfully!")

# ============================================================
# STEP 7: PLOT TRAINING AND VALIDATION LOSSES
# ============================================================

import matplotlib.pyplot as plt

print("\n" + "=" * 60)
print("STEP 7: PLOTTING TRAINING RESULTS")
print("=" * 60)

# Epoch numbers
epochs = range(1, len(train_history) + 1)

# Create the learning curve
plt.figure(figsize=(10, 6))

plt.plot(
    epochs,
    train_history,
    marker="o",
    label="Training Loss"
)

plt.plot(
    epochs,
    val_history,
    marker="s",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")

plt.title("Tiny Transformer Learning Curve")

plt.xticks(list(epochs))
plt.legend()
plt.grid(True)

plt.tight_layout()

# Save the plot
plt.savefig(
    "outputs/learning_curve.png",
    dpi=300,
    bbox_inches="tight"
)

# Display the plot
plt.show()
os.makedirs("outputs", exist_ok=True)
print("Learning curve saved to outputs/learning_curve.png")
print("Step 7 completed successfully!")