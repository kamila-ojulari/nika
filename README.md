# Nika 
## an unofficial AI assistant for Lasu students

Nika is a chatbot that answers students' questions about Lagos State University (LASU): admission, fees, clearance, campus life and recent announcements.

Live demo: https://nika.com.ng

## What it does
- Answers questions using real Lasu information, not guesses(RAG).
- Looks up recent LASU news so answers about announcements stay current.
- when it isn't sure, it says so and points you to the official LASU website.
- Streams replies so answers start appearing quickly.
- Keeps chat history on your own device(browser storage), with no sign-up needed.
- Lets users rate answers with thumbs up/down.

## How it works
1. Knowledge base: LASU information is written as Markdown, split into chunks, emdedded with Gemini embeddings and stored in a FAISS vector index.
2. Per question: the backend retrieves the 4 most relevant chunks, adds recent LASU news (searched with DDGs and acahed in the background), and makes one call to Gemini.
3. Streaming: the answer is streamed to the React frontend as it is generated.
4. Reliability: request timeouts, a fallback model, friendly error messages and caching keep it responsive on free-tier hosting.

## Tech Stack
- AI: Langchain, Google Gemini (chat + embeddings)
- Rtrieval: FAISS, RecursiveCharacterTextSplitter
- News search: DDGS (DuckDuckGo)
- Backend: FastAPI, SQLAlchemy, SQLite
- Frontend: React(vite), react-markdown
- Hosting: Render(backend web service + static site)

## Run it Locally
### Requirements
- Python 3.10+ and Node.js 18+
- A Google Gemini API key

## Backend
git clone https://github.com/kamila-ojulari/nika.git
cd lasu_assistant
python -m venv .venv
#Windows:.venv\\Scripts\activate  macOS/Linux:source.venv/bin/activate
pip install -r requirements.txt

Create a .env file (see .env.example) with your own keys, then build the vector index and start the server:
python build_faiss_index.py
uvicorn main:app --reload

The API runs at http://127.0.0.1:8000 (health check:/health)

## Frontend 
cd frontend
npm install
npm run dev

Open the address Vite prints (usually http://localhost:5173)

## Environment Variables
- GOOGLE_API_KEY: your Gemini API key
- FRONTEND_ORIGIN: Allowed frontend address for CORS, comma seperated
- ADMIN_KEY: Secret key for the private usage-stats endpoint
- VITE_API_URL: (Frontend) address of the backend API

## Privacy
- Chat history is stored in your browser, not on the server.
- Usage statistics store only a timestamp, an anonymous visitor ID and response time, never message text.
- Feedback text is stored only for thumbs-down ratings.
- Messages are sent to Google's Gemini API to generate answers. Don't share personal or sensitive information in the chat.

## Limitations
- Nika can be wrong or out of date. It answers from the information in its knowledge base plus recent news results.
- Hosted on free tiers, so the first request after a quiet period can be slow .
- Stats and feedback are stored on an ephemeral disk and reset when the server restarts.
- A formal evaluation of answer quality (for example with Ragas) is planned but not done yet.

## Author
Built by Kamila NIniola Ojulari, a student at Lagos State University.
