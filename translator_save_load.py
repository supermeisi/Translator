import math
import json
import random
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# =========================================
# Konfiguration
# =========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

MAX_LEN = 20
BATCH_SIZE = 4
EMBED_SIZE = 128
NUM_HEADS = 4
FF_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.1
EPOCHS = 300
LR = 0.001

DATA_FILE = "data_mixed.txt"
MODEL_FILE = "translator_model.pt"
CONFIG_FILE = "translator_config.json"

# =========================================
# Tokenisierung
# =========================================
def tokenize(text):
    return text.lower().strip().split()

# =========================================
# Vokabular
# =========================================
class Vocabulary:
    def __init__(self):
        self.token_to_idx = {
            PAD_TOKEN: 0,
            SOS_TOKEN: 1,
            EOS_TOKEN: 2,
            UNK_TOKEN: 3,
        }
        self.idx_to_token = {idx: tok for tok, idx in self.token_to_idx.items()}

    def build(self, sentences, min_freq=1):
        counter = Counter()
        for sentence in sentences:
            counter.update(tokenize(sentence))

        for token, freq in counter.items():
            if freq >= min_freq and token not in self.token_to_idx:
                idx = len(self.token_to_idx)
                self.token_to_idx[token] = idx
                self.idx_to_token[idx] = token

    def encode(self, text):
        return [self.token_to_idx.get(tok, self.token_to_idx[UNK_TOKEN]) for tok in tokenize(text)]

    def decode(self, indices):
        tokens = []
        for idx in indices:
            token = self.idx_to_token.get(idx, UNK_TOKEN)
            if token == EOS_TOKEN:
                break
            if token not in (SOS_TOKEN, PAD_TOKEN):
                tokens.append(token)
        return " ".join(tokens)

    def to_dict(self):
        return {
            "token_to_idx": self.token_to_idx,
            "idx_to_token": {str(k): v for k, v in self.idx_to_token.items()},
        }

    @classmethod
    def from_dict(cls, data):
        vocab = cls()
        vocab.token_to_idx = data["token_to_idx"]
        vocab.idx_to_token = {int(k): v for k, v in data["idx_to_token"].items()}
        return vocab

    def __len__(self):
        return len(self.token_to_idx)

# =========================================
# Datensatz laden
# =========================================
def load_pairs(filename):
    pairs = []
    with open(filename, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            parts = line.split("\t")
            if len(parts) != 2:
                print(f"Warnung: Zeile {line_number} wird übersprungen, weil kein Tab-Trenner gefunden wurde.")
                continue

            src, tgt = parts
            src = src.strip()
            tgt = tgt.strip()

            if src and tgt:
                pairs.append((src, tgt))

    if not pairs:
        raise ValueError("Keine gültigen Satzpaare gefunden.")

    return pairs

# =========================================
# Dataset
# =========================================
class TranslationDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab, max_len=MAX_LEN):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def pad_sequence(self, seq, pad_idx):
        seq = seq[:self.max_len]
        seq += [pad_idx] * (self.max_len - len(seq))
        return seq

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_text, tgt_text = self.pairs[idx]

        src_ids = self.src_vocab.encode(src_text)
        tgt_ids = self.tgt_vocab.encode(tgt_text)

        src_ids = src_ids + [self.src_vocab.token_to_idx[EOS_TOKEN]]
        tgt_input = [self.tgt_vocab.token_to_idx[SOS_TOKEN]] + tgt_ids
        tgt_output = tgt_ids + [self.tgt_vocab.token_to_idx[EOS_TOKEN]]

        src_ids = self.pad_sequence(src_ids, self.src_vocab.token_to_idx[PAD_TOKEN])
        tgt_input = self.pad_sequence(tgt_input, self.tgt_vocab.token_to_idx[PAD_TOKEN])
        tgt_output = self.pad_sequence(tgt_output, self.tgt_vocab.token_to_idx[PAD_TOKEN])

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_input, dtype=torch.long),
            torch.tensor(tgt_output, dtype=torch.long),
        )

# =========================================
# Positional Encoding
# =========================================
class PositionalEncoding(nn.Module):
    def __init__(self, embed_size, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, embed_size)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, embed_size, 2, dtype=torch.float32) *
            (-math.log(10000.0) / embed_size)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]

# =========================================
# Multi Head Attention
# =========================================
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, num_heads):
        super().__init__()
        if embed_size % num_heads != 0:
            raise ValueError("embed_size muss durch num_heads teilbar sein.")

        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads

        self.q_proj = nn.Linear(embed_size, embed_size)
        self.k_proj = nn.Linear(embed_size, embed_size)
        self.v_proj = nn.Linear(embed_size, embed_size)
        self.out_proj = nn.Linear(embed_size, embed_size)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        Q = self.q_proj(query)
        K = self.k_proj(key)
        V = self.v_proj(value)

        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attention = torch.softmax(scores, dim=-1)
        out = torch.matmul(attention, V)

        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.embed_size)
        return self.out_proj(out)

# =========================================
# Feed Forward
# =========================================
class FeedForward(nn.Module):
    def __init__(self, embed_size, ff_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_size, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_size),
        )

    def forward(self, x):
        return self.net(x)

# =========================================
# Encoder / Decoder Layer
# =========================================
class EncoderLayer(nn.Module):
    def __init__(self, embed_size, num_heads, ff_dim, dropout):
        super().__init__()
        self.attn = MultiHeadAttention(embed_size, num_heads)
        self.ff = FeedForward(embed_size, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        attn_out = self.attn(x, x, x, src_mask)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x

class DecoderLayer(nn.Module):
    def __init__(self, embed_size, num_heads, ff_dim, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(embed_size, num_heads)
        self.cross_attn = MultiHeadAttention(embed_size, num_heads)
        self.ff = FeedForward(embed_size, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.norm3 = nn.LayerNorm(embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask, tgt_mask):
        self_attn_out = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(self_attn_out))

        cross_attn_out = self.cross_attn(x, enc_out, enc_out, src_mask)
        x = self.norm2(x + self.dropout(cross_attn_out))

        ff_out = self.ff(x)
        x = self.norm3(x + self.dropout(ff_out))
        return x

# =========================================
# Transformer
# =========================================
class TransformerTranslator(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        embed_size,
        num_heads,
        ff_dim,
        num_layers,
        dropout,
        max_len,
    ):
        super().__init__()

        self.src_embed = nn.Embedding(src_vocab_size, embed_size)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, embed_size)
        self.pos_enc = PositionalEncoding(embed_size, max_len=max_len)

        self.encoder_layers = nn.ModuleList([
            EncoderLayer(embed_size, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(embed_size, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        self.fc_out = nn.Linear(embed_size, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)

    def make_src_mask(self, src, pad_idx):
        return (src != pad_idx).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt, pad_idx):
        _, tgt_len = tgt.shape
        pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)
        causal_mask = torch.tril(torch.ones((tgt_len, tgt_len), device=tgt.device)).bool()
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(1)
        return pad_mask & causal_mask

    def forward(self, src, tgt, src_pad_idx, tgt_pad_idx):
        src_mask = self.make_src_mask(src, src_pad_idx)
        tgt_mask = self.make_tgt_mask(tgt, tgt_pad_idx)

        src_emb = self.dropout(self.pos_enc(self.src_embed(src)))
        tgt_emb = self.dropout(self.pos_enc(self.tgt_embed(tgt)))

        enc_out = src_emb
        for layer in self.encoder_layers:
            enc_out = layer(enc_out, src_mask)

        dec_out = tgt_emb
        for layer in self.decoder_layers:
            dec_out = layer(dec_out, enc_out, src_mask, tgt_mask)

        return self.fc_out(dec_out)

# =========================================
# Speichern / Laden
# =========================================
def save_model(model, src_vocab, tgt_vocab):
    torch.save(model.state_dict(), MODEL_FILE)

    config = {
        "max_len": MAX_LEN,
        "embed_size": EMBED_SIZE,
        "num_heads": NUM_HEADS,
        "ff_dim": FF_DIM,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "src_vocab": src_vocab.to_dict(),
        "tgt_vocab": tgt_vocab.to_dict(),
    }

    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

def load_model():
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = json.load(f)

    src_vocab = Vocabulary.from_dict(config["src_vocab"])
    tgt_vocab = Vocabulary.from_dict(config["tgt_vocab"])

    model = TransformerTranslator(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        embed_size=config["embed_size"],
        num_heads=config["num_heads"],
        ff_dim=config["ff_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        max_len=config["max_len"],
    ).to(DEVICE)

    state_dict = torch.load(MODEL_FILE, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    return model, src_vocab, tgt_vocab, config["max_len"]

# =========================================
# Training
# =========================================
def train_model(model, dataloader, optimizer, criterion, src_pad_idx, tgt_pad_idx):
    model.train()
    total_loss = 0.0

    for src, tgt_input, tgt_output in dataloader:
        src = src.to(DEVICE)
        tgt_input = tgt_input.to(DEVICE)
        tgt_output = tgt_output.to(DEVICE)

        optimizer.zero_grad()

        logits = model(src, tgt_input, src_pad_idx, tgt_pad_idx)
        logits = logits.view(-1, logits.size(-1))
        tgt_output = tgt_output.view(-1)

        loss = criterion(logits, tgt_output)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)

# =========================================
# Übersetzung
# =========================================
def translate_sentence(model, sentence, src_vocab, tgt_vocab, max_len):
    model.eval()

    src_ids = src_vocab.encode(sentence) + [src_vocab.token_to_idx[EOS_TOKEN]]
    src_ids = src_ids[:max_len]
    src_ids += [src_vocab.token_to_idx[PAD_TOKEN]] * (max_len - len(src_ids))

    src_tensor = torch.tensor([src_ids], dtype=torch.long).to(DEVICE)

    generated = [tgt_vocab.token_to_idx[SOS_TOKEN]]

    for _ in range(max_len):
        tgt_tensor = torch.tensor([generated], dtype=torch.long).to(DEVICE)

        with torch.no_grad():
            logits = model(
                src_tensor,
                tgt_tensor,
                src_vocab.token_to_idx[PAD_TOKEN],
                tgt_vocab.token_to_idx[PAD_TOKEN],
            )

        next_token = logits[0, -1].argmax(dim=-1).item()
        generated.append(next_token)

        if next_token == tgt_vocab.token_to_idx[EOS_TOKEN]:
            break

    return tgt_vocab.decode(generated)

# =========================================
# Training starten
# =========================================
def run_training():
    random.seed(42)
    torch.manual_seed(42)

    pairs = load_pairs(DATA_FILE)

    src_sentences = [src for src, _ in pairs]
    tgt_sentences = [tgt for _, tgt in pairs]

    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()

    src_vocab.build(src_sentences)
    tgt_vocab.build(tgt_sentences)

    dataset = TranslationDataset(pairs, src_vocab, tgt_vocab, max_len=MAX_LEN)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = TransformerTranslator(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        embed_size=EMBED_SIZE,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        max_len=MAX_LEN,
    ).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.token_to_idx[PAD_TOKEN])

    for epoch in range(1, EPOCHS + 1):
        loss = train_model(
            model,
            dataloader,
            optimizer,
            criterion,
            src_vocab.token_to_idx[PAD_TOKEN],
            tgt_vocab.token_to_idx[PAD_TOKEN],
        )

        if epoch % 20 == 0:
            print(f"Epoch {epoch:3d} | Loss: {loss:.4f}")

    save_model(model, src_vocab, tgt_vocab)
    print(f"\nModell gespeichert in '{MODEL_FILE}'")
    print(f"Konfiguration gespeichert in '{CONFIG_FILE}'")

# =========================================
# Geladenes Modell testen
# =========================================
def run_translate():
    model, src_vocab, tgt_vocab, max_len = load_model()

    print("Modell geladen.")
    print("Interaktiver Übersetzungsmodus. Leere Eingabe beendet.\n")

    while True:
        text = input("Deutsch: ").strip().lower()
        if not text:
            break

        translation = translate_sentence(model, text, src_vocab, tgt_vocab, max_len)
        print("Englisch:", translation)
        print()

# =========================================
# Hauptmenü
# =========================================
def main():
    print("1 = Modell trainieren und speichern")
    print("2 = Gespeichertes Modell laden und übersetzen")
    choice = input("Auswahl: ").strip()

    if choice == "1":
        run_training()
    elif choice == "2":
        run_translate()
    else:
        print("Ungültige Auswahl.")

if __name__ == "__main__":
    main()
