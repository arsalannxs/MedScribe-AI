import json
import time
import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="MedScribe AI Clinical Copilot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

EOS_IDX = 4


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


with open("saved_models/vocab.json", "r", encoding="utf-8") as f:
    vocab_data = json.load(f)
    word_to_idx = vocab_data["word_to_idx"]
    idx_to_word = {int(k): v for k, v in vocab_data["idx_to_word"].items()}

with open("data/clinical_corpus.json", "r", encoding="utf-8") as f:
    RX_PROTOCOLS = json.load(f)["rx_protocols"]

checkpoint = torch.load("saved_models/medscribe_lstm.pth", map_location="cpu", weights_only=True)
MAX_SEQ_LEN = checkpoint["max_seq_len"]
model = MedScribeLSTM(vocab_size=checkpoint["vocab_size"])
model.load_state_dict(checkpoint["model_state"])
model.eval()

SAMPLE_PATIENTS = [
    {
        "uhid": "UHID-2026-8841",
        "name": "Aarav Kulkarni",
        "age": 34,
        "gender": "Male",
        "blood_group": "B+",
        "allergies": "No Known Drug Allergies",
        "chief_complaint": "Fever & Sore Throat (3 Days)",
        "vitals": {
            "bp": "122/80 mmHg",
            "hr": "92 bpm",
            "temp": "101.4 °F",
            "spo2": "98%",
            "weight": "72 kg"
        },
        "starter_note": "Patient presents with high grade "
    },
    {
        "uhid": "UHID-2026-8842",
        "name": "Meera Deshmukh",
        "age": 48,
        "gender": "Female",
        "blood_group": "O+",
        "allergies": "Penicillin",
        "chief_complaint": "Epigastric Burning & Reflux",
        "vitals": {
            "bp": "128/84 mmHg",
            "hr": "78 bpm",
            "temp": "98.6 °F",
            "spo2": "99%",
            "weight": "64 kg"
        },
        "starter_note": "Patient complains of epigastric "
    },
    {
        "uhid": "UHID-2026-8843",
        "name": "Rajeshwar Nair",
        "age": 59,
        "gender": "Male",
        "blood_group": "A+",
        "allergies": "Sulfa Drugs",
        "chief_complaint": "Elevated BP & Occipital Headache",
        "vitals": {
            "bp": "152/96 mmHg",
            "hr": "84 bpm",
            "temp": "98.4 °F",
            "spo2": "97%",
            "weight": "81 kg"
        },
        "starter_note": "Known case of hypertension "
    },
    {
        "uhid": "UHID-2026-8844",
        "name": "Sneha Joshi",
        "age": 27,
        "gender": "Female",
        "blood_group": "AB+",
        "allergies": "Dust Mites",
        "chief_complaint": "Dry Cough & Nasal Congestion",
        "vitals": {
            "bp": "116/76 mmHg",
            "hr": "80 bpm",
            "temp": "99.1 °F",
            "spo2": "99%",
            "weight": "56 kg"
        },
        "starter_note": "Patient reports dry cough "
    }
]


class PredictRequest(BaseModel):
    section: str  # "SYMPTOMS" or "RX"
    text: str
    clinical_context: str = ""


def lookup_token_id(token: str) -> int:
    if token in word_to_idx:
        return word_to_idx[token]
    for w, idx in word_to_idx.items():
        if w.lower() == token.lower():
            return idx
    return 1  # <UNK>


def get_next_token_probs(token_ids: list[int]):
    context = token_ids[-MAX_SEQ_LEN:]
    padded = [0] * (MAX_SEQ_LEN - len(context)) + context
    x = torch.tensor([padded], dtype=torch.long)
    with torch.no_grad():
        logits = model(x)[0]
        logits[0:4] = -1e9  # Mask <PAD>, <UNK>, <SEC_SYMPTOMS>, <SEC_RX>
        probs = torch.softmax(logits, dim=-1)
    return probs


def recommend_rx_protocol(clinical_text: str):
    lower_text = clinical_text.lower()
    matched = []
    seen_drugs = set()
    for proto in RX_PROTOCOLS:
        if any(kw in lower_text for kw in proto["keywords"]):
            for med in proto["medicines"]:
                if med["drug"] not in seen_drugs:
                    seen_drugs.add(med["drug"])
                    matched.append(med)
    return matched


@app.get("/api/patients")
def get_patients():
    return {"patients": SAMPLE_PATIENTS}


@app.post("/api/predict")
def predict_clinical(req: PredictRequest):
    start_time = time.perf_counter()

    section = req.section.upper()
    sec_token = "<SEC_SYMPTOMS>" if section == "SYMPTOMS" else "<SEC_RX>"
    sec_id = word_to_idx[sec_token]

    raw_text = req.text
    ends_with_space = raw_text.endswith(" ") or raw_text.endswith("\n") or len(raw_text) == 0
    tokens = raw_text.strip().split() if raw_text.strip() else []

    partial_prefix = ""
    if not ends_with_space and tokens:
        partial_prefix = tokens[-1]
        context_tokens = tokens[:-1]
    else:
        context_tokens = tokens

    token_ids = [sec_id] + [lookup_token_id(t) for t in context_tokens]
    probs = get_next_token_probs(token_ids)

    candidates = []
    for idx in range(5, len(idx_to_word)):
        word = idx_to_word[idx]
        if partial_prefix and not word.lower().startswith(partial_prefix.lower()):
            continue
        candidates.append((word, float(probs[idx]) * 100))

    candidates.sort(key=lambda x: x[1], reverse=True)
    top_5 = [{"token": w, "probability": round(p, 1)} for w, p in candidates[:5]]

    # 3-token clinical lookahead (stops at <EOS>)
    ghost_parts = []
    sim_ids = list(token_ids)
    top_idx = int(torch.argmax(probs).item())
    finished = (not partial_prefix) and (len(context_tokens) > 0) and (top_idx == EOS_IDX)

    if top_5 and not finished:
        first_tok = top_5[0]["token"]
        if partial_prefix:
            ghost_parts.append(first_tok[len(partial_prefix):])
        else:
            prefix_space = "" if ends_with_space else " "
            ghost_parts.append(prefix_space + first_tok)

        sim_ids.append(lookup_token_id(first_tok))

        for _ in range(2):
            next_probs = get_next_token_probs(sim_ids)
            next_idx = int(torch.argmax(next_probs).item())
            if next_idx == EOS_IDX:
                break
            next_tok = idx_to_word[next_idx]
            ghost_parts.append(" " + next_tok)
            sim_ids.append(next_idx)

    recommended_rx = recommend_rx_protocol(req.clinical_context or req.text)
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return {
        "section": section,
        "section_token": sec_token,
        "top_predictions": top_5,
        "ghost_text": "".join(ghost_parts),
        "recommended_rx": recommended_rx,
        "latency_ms": latency_ms
    }