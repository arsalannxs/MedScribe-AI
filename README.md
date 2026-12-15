# MedScribe AI — Doctor EHR & Prescription Autocomplete Copilot

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-3.4-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)

**MedScribe AI** is a real-time, full-stack Clinical Decision Support and Electronic Health Record (EHR) copilot designed to accelerate medical documentation and eliminate repetitive typing or dosage formatting errors during outpatient consultations.

Powered by a **Section-Conditioned 2-Layer PyTorch LSTM**, MedScribe switches seamlessly between clinical symptom transcription (`<SEC_SYMPTOMS>`) and structured medication dosage generation (`<SEC_RX>`), offering VS Code-style inline ghost-text autocomplete (`Tab` to accept), protocol-based Rx auto-population, and a live **One-Click Print / Save PDF** A4 prescription sheet.

---

## Key Features

* **3-Pane Doctor EHR Dashboard:**
  * **Left Panel:** Outpatient queue with editable live vitals (`BP`, `HR`, `Temp`, `SpO2`, `Weight`) and prominent drug allergy alerts.
  * **Center Panel:** Dual-section AI Clinical Pad (Symptoms/Diagnosis editor + Medication Dosage composer) with live ML latency telemetry.
  * **Right Panel:** Real-time formatted hospital prescription preview with clinic letterhead, patient demographics, Rx table, and doctor signature block.
* **Section-Conditioned Sequence Modeling:** Uses a shared 2-layer LSTM conditioned via prefix control tokens (`<SEC_SYMPTOMS>` vs. `<SEC_RX>`) to adapt predictions between clinical examination findings and standardized dosage regimens (`650mg TID after food`, `40mg OD`, etc.).
* **Inline Ghost-Text Autocomplete (`Tab` to Accept):** Multi-token greedy lookahead rendered inside both clinical inputs via a dual-layer mirrored text overlay, terminating cleanly at `<EOS>`.
* **One-Click Protocol Rx Auto-Fill:** Analyzes entered symptoms and provisional diagnosis against verified clinical protocols to suggest and auto-populate standard medications into the prescription table.
* **One-Click Print / Save PDF:** Custom `@media print` CSS stylesheets isolate the `#printable-prescription` sheet so doctors can print or export clean A4 PDF prescriptions without dashboard clutter.

---

## System Architecture

```mermaid
flowchart LR
    A[Doctor EHR UI: Clinical Notes / Rx Composer] -->|Active Section + Draft Text| B[FastAPI Clinical Server]
    B --> C{Section Router}
    C -->|Clinical Notes Focused| D[Inject SEC_SYMPTOMS]
    C -->|Dosage Builder Focused| E[Inject SEC_RX]
    D --> F[2-Layer PyTorch LSTM]
    E --> F
    F -->|Top-5 Softmax + 3-Token Lookahead| G[Protocol Rx Matcher]
    G -->|Ghost Text + Suggested Meds + Telemetry JSON| A
    A -->|Print Trigger| H[A4 Print / PDF Prescription Sheet]
```

### How It Works Under the Hood
1. **Control-Token Conditioning:** The vocabulary reserves indices `0–4` for `<PAD>`, `<UNK>`, `<SEC_SYMPTOMS>`, `<SEC_RX>`, and `<EOS>`. Prepending the active section token at index `0` steers the LSTM hidden states ($h_t, c_t$) toward either clinical terminology or standardized pharmacological dosages.
2. **Prefix-Aware Medical Completion:** When typing partial drug names or clinical terms (e.g., `Tab. Para`), the backend filters softmax candidates matching the prefix and completes the drug strength, frequency (`OD`, `BID`, `TID`, `HS`, `SOS`), and duration inline.
3. **Greedy Lookahead with `<EOS>` Pruning:** After selecting the highest-probability next token, the engine simulates up to 2 additional forward steps and halts immediately when `<EOS>` is predicted.
4. **Clinical Protocol Extraction:** Free-text symptoms in the clinical pad are cross-referenced with `rx_protocols` in `clinical_corpus.json` to recommend structured medication rows (`Drug`, `Dosage`, `Timing`, `Duration`).

---

## Project Structure

```text
medscribe-ai/
├── backend/
│   ├── data/
│   │   └── clinical_corpus.json     # Clinical notes, dosage sequences & Rx protocol rules
│   ├── saved_models/                # Generated automatically after running train.py
│   │   ├── medscribe_lstm.pth       # Trained PyTorch LSTM weights & sequence config
│   │   └── vocab.json               # Medical token-to-index and index-to-token mappings
│   ├── main.py                      # FastAPI server, patient queue, LSTM inference & Rx matcher
│   ├── requirements.txt             # Python dependencies
│   └── train.py                     # Sequence preprocessing & PyTorch LSTM training script
├── frontend/
│   ├── src/
│   │   ├── App.jsx                  # 3-pane EHR Dashboard, Ghost-Text Pad & A4 Rx Preview
│   │   ├── index.css                # Tailwind CSS directives & @media print A4 rules
│   │   └── main.jsx                 # React entry point
│   ├── index.html
│   ├── package.json
│   ├── postcss.config.js
│   └── tailwind.config.js
├── .gitignore
└── README.md
```

---

## Getting Started

### Prerequisites
* **Python** 3.10 or higher
* **Node.js** 18+ and **npm**

### 1. Clone the Repository
```bash
git clone [https://github.com/arsalannxs/MedScribe-AI.git](https://github.com/arsalannxs/MedScribe-AI.git)
cd MedScribe-AI
```

### 2. Backend Setup & Model Training
Open a terminal and run:

```bash
cd backend
python -m venv venv

# Activate virtual environment:
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Mac / Linux:
source venv/bin/activate

# Install dependencies and train the LSTM model:
pip install -r requirements.txt
python train.py

# Start the FastAPI server:
uvicorn main:app --reload --port 8000
```
*The API will run at `http://127.0.0.1:8000` (Interactive Swagger docs available at `http://127.0.0.1:8000/docs`).*

### 3. Frontend Setup
Open a second terminal window and run:

```bash
cd frontend
npm install
npm run dev
```
*Open `http://localhost:5173` in your browser.*

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/patients` | Retrieves the outpatient queue with demographics, vitals, and allergy alerts. |
| `POST` | `/api/predict` | Runs section-conditioned LSTM inference, 3-token lookahead, and protocol Rx matching. |

**Sample `POST /api/predict` Request:**
```json
{
  "section": "RX",
  "text": "Tab. Paracetamol ",
  "clinical_context": "Patient presents with high grade fever and sore throat for three days."
}
```

**Sample Response:**
```json
{
  "section": "RX",
  "section_token": "<SEC_RX>",
  "top_predictions": [
    { "token": "650mg", "probability": 98.4 },
    { "token": "500mg", "probability": 0.9 }
  ],
  "ghost_text": "650mg TID after",
  "recommended_rx": [
    {
      "drug": "Tab. Paracetamol 650mg",
      "dosage": "1-1-1 (TID)",
      "timing": "After Food",
      "duration": "5 Days"
    }
  ],
  "latency_ms": 10.25
}
```

---

## Disclaimer

> **Academic & Educational Prototype:** MedScribe AI is built strictly for educational demonstration and research in clinical NLP sequence modeling. It is not a certified medical device and must not be used for real-world clinical diagnosis or patient prescribing without licensed physician verification.

---

## Future Improvements

* **Drug-Allergy & Interaction Guardrails:** Cross-check prescribed medications against the active patient's `allergies` profile (e.g., flagging beta-lactam prescriptions when `Penicillin` allergy is recorded).
* **Larger Clinical Corpora:** Fine-tune on de-identified transcription datasets such as **MTSamples** or **MIMIC-III** discharge summaries with subword tokenization.
* **ICD-10 Auto-Coding:** Map provisional diagnoses automatically to standardized ICD-10 diagnostic codes on the printed prescription.

---

## Author

**Arsalan** — [GitHub (@arsalannxs)](https://github.com/arsalannxs)
