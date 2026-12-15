import json
import os
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

os.makedirs("saved_models", exist_ok=True)


class MedScribeLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.15)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        return self.fc(lstm_out[:, -1, :])


def train():
    with open("data/clinical_corpus.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)

    # Reserve indices: 0=<PAD>, 1=<UNK>, 2=<SEC_SYMPTOMS>, 3=<SEC_RX>, 4=<EOS>
    special_tokens = ["<PAD>", "<UNK>", "<SEC_SYMPTOMS>", "<SEC_RX>", "<EOS>"]
    vocab = {tok: idx for idx, tok in enumerate(special_tokens)}

    tokenized_sequences = []
    for item in corpus["sequences"]:
        sec_token = "<SEC_SYMPTOMS>" if item["section"] == "SYMPTOMS" else "<SEC_RX>"
        tokens = item["text"].strip().split()
        for tok in tokens:
            if tok not in vocab:
                vocab[tok] = len(vocab)
        tokenized_sequences.append([sec_token] + tokens + ["<EOS>"])

    idx_to_word = {idx: word for word, idx in vocab.items()}

    MAX_SEQ_LEN = 16
    X_data, y_data = [], []

    for seq in tokenized_sequences:
        token_ids = [vocab[t] for t in seq]
        for i in range(1, len(token_ids)):
            context = token_ids[max(0, i - MAX_SEQ_LEN):i]
            target = token_ids[i]
            padded = [0] * (MAX_SEQ_LEN - len(context)) + context
            X_data.append(padded)
            y_data.append(target)

    X_tensor = torch.tensor(X_data, dtype=torch.long)
    y_tensor = torch.tensor(y_data, dtype=torch.long)

    loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=16, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MedScribeLSTM(vocab_size=len(vocab), embed_dim=64, hidden_dim=128).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    model.train()
    for epoch in range(200):
        total_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/200] - Loss: {total_loss / len(loader):.4f}")

    torch.save({
        "model_state": model.state_dict(),
        "vocab_size": len(vocab),
        "max_seq_len": MAX_SEQ_LEN
    }, "saved_models/medscribe_lstm.pth")

    with open("saved_models/vocab.json", "w", encoding="utf-8") as f:
        json.dump({"word_to_idx": vocab, "idx_to_word": idx_to_word}, f, indent=2)

    print(f"MedScribe LSTM saved! Total medical tokens: {len(vocab)}")


if __name__ == "__main__":
    train()