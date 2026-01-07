# Weaviate PDF Ingestion (Multi2Vec Google + OpenAI captions)

Questo repository contiene uno script (`weaviate_v2_cloud.py`) per indicizzare tavole/disegni meccanici in **Weaviate Cloud** a partire da file **PDF**:

- ogni pagina del PDF viene renderizzata in **PNG**
- l’immagine viene salvata (base64) in Weaviate
- (opzionale) viene generata una **caption** “solo geometria” tramite **OpenAI Vision**
- l’embedding multimodale viene calcolato da Weaviate usando **Multi2Vec Google (Vertex AI)**

> ⚠️ **Non committare mai** `.env`, `sa.json` o chiavi API. Aggiungili al `.gitignore`.

---

## Prerequisiti

- Python **3.10+**
- Una istanza **Weaviate Cloud** + **API Key**
- Un **Service Account GCP** con permessi per usare Vertex AI embeddings
  - scarica il JSON e salvalo localmente (es. `sa.json`)
- (Opzionale) una **OpenAI API Key** se vuoi generare la caption (altrimenti puoi usare `--no-caption`)

### Dipendenze di sistema (pdf2image)
`pdf2image` richiede **Poppler**.

- Ubuntu/Debian:
  - `sudo apt-get update && sudo apt-get install -y poppler-utils`
- macOS (Homebrew):
  - `brew install poppler`
- Windows:
  - installa Poppler e aggiungi `bin/` al PATH (vedi docs di pdf2image)

---

## Installazione

```bash
python -m venv .venv
source .venv/bin/activate  # su Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

---

## Configurazione (.env)

Crea un file `.env` nella root del progetto (oppure esporta le variabili d’ambiente).

Esempio (vedi anche `.env.example`):

```ini
WEAVIATE_URL="https://<your-cluster>.weaviate.cloud"
WEAVIATE_API_KEY="xxxxxxxxxxxxxxxx"

# path al service account JSON
GCP_SERVICE_ACCOUNT_JSON="sa.json"

# opzionale: se vuoi caption via OpenAI
OPENAI_API_KEY="sk-..."
OPENAI_MODEL="gpt-4.1-mini"

# opzionale: default path
PDF_DIR="data/pdf"
IMG_DIR="data/pdf_pages"

# opzionale: tuning
PDF_DPI=100
MM_IMAGE_WEIGHT=0.5
MM_TEXT_WEIGHT=0.5
VERTEX_LOCATION="us-central1"
VERTEX_MODEL_ID="multimodalembedding@001"
INSERT_SLEEP_S=0
```

---

## Uso

Indicizza tutti i PDF dentro `data/pdf`:

```bash
python weaviate_v2_cloud.py
```

Oppure specifica directory e DPI:

```bash
python weaviate_v2_cloud.py --pdf-dir ./my_pdfs --img-dir ./tmp_pages --dpi 120
```

Se non vuoi generare caption (solo immagine + metadata):

```bash
python weaviate_v2_cloud.py --no-caption
```

---

## Schema Weaviate

Lo script crea (se non esiste) una collection `Sinde` (configurabile con `--collection`) con properties:

- `name` (TEXT)
- `source_pdf` (TEXT)
- `page_index` (INT)
- `mediaType` (TEXT)
- `image_b64` (BLOB)
- `caption` (TEXT)

Vectorizer: **multi2vec_google** con:
- `image_fields=["image_b64"]`
- `text_fields=["caption"]`
- pesi configurabili (`MM_IMAGE_WEIGHT`, `MM_TEXT_WEIGHT`)

---

## Sicurezza

- Ruota le chiavi che sono finite in file pubblici in passato.
- Metti in `.gitignore` almeno:
  - `.env`
  - `sa.json`
  - `data/` (se contiene materiale sensibile)

---

## Troubleshooting

- **Poppler mancante**: errori tipo `Unable to get page count` / `pdftoppm not found` → installa Poppler.
- **Token Vertex scaduto**: lo script refresh-a il token in background (~55 min). Se l’ingestion dura molto, assicurati che il processo resti in esecuzione.
- **Permessi GCP**: se ricevi errori Vertex, verifica che il service account abbia accesso a Vertex AI e al modello di embedding.

---
