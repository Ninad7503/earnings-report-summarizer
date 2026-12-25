# AI Earnings Report Summarizer

A web app that turns an earnings report (PDF or pasted text) into five clear bullet points and answers questions about it.

**Live demo:** https://earnings-report-summarizer.streamlit.app

## Features
- Five fixed bullets: revenue, profit or loss, guidance, cash and risks, company updates
- Prompted to say "Not stated in the report" instead of guessing
- "Ask this report" shows the passages retrieved for each answer
- Switches to a backup model when the main one is overloaded

## How it works
- **Summary:** the full report goes to Gemini in one call, so nothing is left out of the input
- **Q&A (RAG):** report → chunks → embeddings → vector store → 4 closest chunks → Gemini → answer
- **Caching:** each report is indexed once, then reused for later questions

## Tech stack
Python, Streamlit, Gemini API, LangChain, pypdf

## What I learned
An AI summary can get every number right and still miss the biggest risk. My first summary of a real report overlooked a warning that the company might struggle to stay in business. I updated the prompt to look explicitly for financial risks, then tested it on real earnings reports.

## Limitations
- Cannot read scanned PDFs
- PDF tables may lose their layout
- AI output can be wrong, so check figures against the original
- Use public reports only, because text is sent to Google's Gemini API
- Not investment advice

## Run locally
Requires Python 3.12 or newer and a free Gemini API key from Google AI Studio.

```bash
git clone https://github.com/Ninad7503/earnings-report-summarizer.git
cd earnings-report-summarizer
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
echo "GOOGLE_API_KEY=your_key" > .env
streamlit run app.py
```