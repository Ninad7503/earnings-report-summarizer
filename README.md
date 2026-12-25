# AI Earnings Report Summarizer

Turns an earnings report (PDF or pasted text) into five bullet points and answers questions about it.

**Live demo:** ADD LINK

![Screenshot](screenshot.png)

## Features
- Five fixed bullets: revenue, profit or loss, guidance, cash and risks, company updates
- Says "Not stated in the report" instead of guessing
- "Ask this report" shows the passages retrieved for each answer
- Switches to a backup model when the main one is overloaded

## How it works
- **Summary:** the full report goes to Gemini in one call
- **Q&A (RAG):** report → chunks → embeddings → vector store → 4 closest chunks → Gemini → answer

## Tech stack
Python, Streamlit, Gemini API, LangChain, pypdf

## Testing
| Report | Questions asked | Correct |
|---|---|---|
| Citius Oncology FY2026 | FILL IN | FILL IN |
| Boqii H1 FY2027 | FILL IN | FILL IN |

## What I learned
WRITE THIS YOURSELF

## Limitations
- Cannot read scanned PDFs
- PDF tables may lose their layout
- AI output can be wrong, so check figures against the original
- Not investment advice

## Run locally
```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo "GOOGLE_API_KEY=your_key" > .env
streamlit run app.py
```