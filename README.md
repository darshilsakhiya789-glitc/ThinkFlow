# ThinkFlow
A simple streaming LangGraph chatbot with one chat input, inline PDF attachments, automatic source routing, Gemini, and persistent named conversations.

Inspired by the learning-oriented structure of the [CampusX LangGraph chatbot repository](https://github.com/campusx-official/chatbot-in-langgraph). This is a fresh, local, single-user implementation; no project data or code from the earlier projects is required.

## 1. Problem statement

A normal chatbot can answer questions clearly, but it may confidently make up information. It can also lose conversation history when restarted. ThinkFlow keeps the interface simple, saves chats under meaningful titles, and automatically uses source-backed answers where appropriate, without asking you to choose a mode.

**No LLM can guarantee zero hallucinations.** For source-backed answers, the app refuses to present an answer if the model cannot supply an actual excerpt from a retrieved source. This checks the existence of each quote, but does not mathematically prove the answer's claims follow from the quote. Read the evidence when accuracy matters. General chat is clearly marked as not independently verified.

## 2. Get started (Windows / VS Code)

1. Extract the ZIP. Open the ThinkFlow folder in VS Code.
2. Open the terminal in that folder. Use Python 3.11 or 3.12 (tested with 3.12).
3. Create a virtual environment and install the dependencies using its interpreter:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

   If the Python launcher is unavailable, use `python -m venv .venv` after checking `python --version`.

4. Create a local .env file:

```powershell
Copy-Item .env.example .env
```

5. Open .env in VS Code and replace the example value:

```dotenv
GEMINI_API_KEY=your_actual_key_here
GEMINI_API_KEY_2=
GEMINI_MODEL=gemini-3.8-flash
GEMINI_FALLBACK_MODEL=gemini-3.5-flash-lite
```

   Get a key from [Google AI Studio](https://aistudio.google.com/api-keys). A second key is optional. Both configured models had text generation free tiers when the project was prepared; availability and quotas can change. Choose models enabled for your account and use an unbilled Google Cloud project to avoid paid API usage. Do not enable billing merely to fix an error.

6. Start the app:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

   Open the address printed by Streamlit (usually http://localhost:8501). Stop with Ctrl+C.

Using the virtual environment's python.exe directly prevents dependencies from accidentally installing into your global Python installation. In VS Code, select .venv as the Python interpreter.

**macOS/Linux:** use `python3 -m venv .venv`, `.venv/bin/python -m pip install -r requirements.txt`, `cp .env.example .env`, then `.venv/bin/python -m streamlit run app.py`.

**Updating an existing ThinkFlow installation:** back up your existing .env and data folder before replacing the source files. This ZIP contains no real API key, virtual environment or database. Keep the old .env and data/chat_history.db in the app folder to retain your history and PDF attachments. Reinstall requirements in your existing virtual environment because the new composer needs a recent Streamlit version.

## 3. How to use it

There is only one chat input. There are no mode buttons.

- **Normal chat:** ask questions normally, including programming questions. For example, “Explain Python generators with code.” Gemini streams its response live.
- **Factual lookup:** recognizable encyclopedia questions such as “Who invented Python?” automatically search Wikipedia, then stream source-backed answer paragraphs with links. You do not need to select a mode. The lookup is not a complete web search.
- **PDF Q&A:** click the attachment icon inside the chat input, choose a text-based PDF, type your question, and submit. If you submit only a file, the chatbot starts with an overview. Ask “Explain lexical analysis” or “Explain pages 3–5.” Page references and supporting quotes appear below the answer. No PDF is preloaded.
- **Follow-up questions:** an attached PDF stays active in that conversation, so subsequent questions are answered from its text. Attach a different PDF to replace it. Click **Remove** next to the active document to return to normal chat. Previous messages remain.
- **Chat history:** click a meaningful title in the sidebar to reopen a conversation. Use **New chat** to start a fresh conversation. Rename or delete it in **Manage conversation**.
- **API failure:** click Retry last question. If an API stream breaks after emitting text, the partial draft is discarded instead of mixing answers or saving an incomplete turn.

## 4. Architecture and workflow

```text
User enters a question in Streamlit
                |
                v
         LangGraph START
                |
       Automatic router
        /        |        \
   General   Wikipedia    PDF
      |         lookup   stored text
      |          |        retrieval
      |          +---------+
      |                    |
      |              Gemini + evidence
      |                    |
    Gemini          Check source IDs
   (stream)         and exact quotes
      |              (stream blocks)
      |                    |
      |        supported answer OR refusal
      +--------------------+
                |
        Save completed turn
       (SQLite checkpointer)
                |
         LangGraph END
                |
       Display answer and sources
```

### A. Automatic routing

The simple route() function in backend.py checks whether the current conversation has an attached PDF. If so, it routes to PDF retrieval. Otherwise, recognizable factual question patterns (such as "who invented", "when was", and "history of") route to Wikipedia, and other questions route to general Gemini chat. An explicit request to summarize an unattached PDF asks the user to attach one. Requests for live news or current data are not routed to Wikipedia.

This is a lightweight rule-based router, not an LLM classifier. It avoids an extra Gemini request on every turn and is straightforward to explain in an interview. It does not recognize every possible factual question; general answers remain labeled as unverified.

### B. Chat memory: why keep an internal thread ID?

LangGraph uses a stable thread_id to know which conversation belongs to which user conversation. A UUID is a good storage key because two chat titles can be identical, and titles can change.

- Internal ID: random UUID. Hidden from the user.
- Title: based on the first successfully processed question, e.g. "Explain Python generators". Can be renamed.
- Short-term context: the last six question/answer exchanges are sent to the LLM (up to 4,000 characters per message).
- Persistent history: SQLite stores completed conversation turns and associated checkpoints. Restarting the app does not lose them.
- Isolation: new chats get new thread IDs. No cross-chat personal memory is retrieved.

This is persistent conversation memory, not a global long-term user profile. The title is generated locally, so it consumes no extra LLM requests.

### C. How the PDF workflow works

1. Extract text from the PDF once using pypdf.
2. Split page text into 2,400-character segments with a small 200-character overlap. Store them with the original page numbers in SQLite.
3. For smaller documents (up to the context budget), send all extracted text to Gemini.
4. For large documents, select segments using query word overlap and recent question context. Broad summary requests sample across the whole document rather than forcing keyword matches. Page-specific queries select those pages.
5. Ask Gemini to return structured JSON. Every answer paragraph needs a source ID plus an exact excerpt.
6. Check that the source ID exists and its quote occurs in the actual extracted text. Invalid or absent evidence leads to an honest refusal.
7. Show the source page number and excerpt alongside the generated answer.

We deliberately do not use an embedding model, vector database, BM25 package, heavy reranking model or multi-agent system in this beginner version. The retrieval code is small and easy to understand. It is lexical, not semantic; synonyms or complex questions on very large PDFs can be missed. Large-document overviews are explicitly marked as partial, and the program does not promise a complete summary of unread pages.

### D. Wikipedia workflow

The MediaWiki API returns up to four relevant article introductions. Gemini receives only this retrieved text as factual evidence, and the same quote checks apply. The UI shows the actual source URL from the API. No paid Google Search grounding is used.

The automatic Wikipedia route sends the search query to Wikipedia, and the retrieved text to Gemini. It is useful for general knowledge, not exhaustive research, current news, or verification against official sources.

### E. Real streaming

1. gemini.py calls the Gemini SDK's generate_content_stream() method.
2. Every actual API text chunk is forwarded to a callback.
3. The LangGraph node uses get_stream_writer() to emit custom events.
4. app.py iterates graph.stream(..., stream_mode="custom") and updates the assistant message immediately.
5. After completion, the complete answer is committed once to the SQLite checkpointer.

For general conversation, text appears as Gemini delivers chunks. For PDF and Wikipedia, Gemini streams JSON and VerifiedBlockStream waits for a full paragraph object. It verifies the source ID and exact supporting quotation before displaying that paragraph. The complete JSON is checked again before saving. If an invalid final response or API failure occurs, the draft is replaced by a refusal/error instead of being stored as a successful answer. This means source-based streaming may appear paragraph by paragraph instead of token by token.

### F. Gemini error handling

The model helper loads the key from .env on the backend. There are no API keys in the interface or project ZIP.

- 503 / temporary server errors: one bounded retry with a short delay, then another configured key/model when available.
- 429: try the optional second key and fallback model; otherwise show a quota message.
- Invalid/unavailable key or model: try the remaining configured combinations then show a safe error.
- No secrets or raw API exceptions are shown in the UI.

A backup key from the same Google project can share quota. Changing keys cannot guarantee a fix for a service-wide outage. The model names are configurable as Google changes available models.

## 5. File structure

```text
ThinkFlow/
  app.py                 Streamlit interface
  backend.py             LangGraph workflow and memory
  gemini.py              Gemini API helper and retries
  evidence.py            PDF parsing, source search, verification
  storage.py             SQLite chat titles and documents
  test_chat.py           Offline tests with mocked Gemini
  requirements.txt      Python dependencies
  .env.example           Safe key template
  .gitignore             Excludes secrets and local data
  .streamlit/config.toml UI theme and upload limit
  README.md              This guide
```

The application creates data/chat_history.db on first run. Back it up if you want to preserve history. It is private local data and is excluded from Git.

## 6. Test the code

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_chat.py
```

The 12 offline tests use temporary SQLite databases and mock Gemini responses. They cover persistent history, isolated chats, automatic routing, stream events, citation handling, interrupted streams, failed lookup, retry behavior, deletion, and large document summary selection. A Streamlit interface test also submitted an actual generated PDF using the chat attachment control, asked a follow-up, removed it, and returned to normal chat with mocked Gemini responses. Live Gemini streaming was not tested because no user API key is included.

## 7. Limitations and privacy

- Text-based PDFs only; no OCR, scanned-page recognition, or visual diagram understanding.
- The application supports one PDF per chat. Files are limited to 20 MB, 300 pages, and 1 million extracted characters.
- The source-matching verifier catches fabricated quotes and invented source IDs, but not every incorrect interpretation. General answers are not source-grounded.
- Automatic Wikipedia retrieval uses article introductions, not a comprehensive search across the web. The rule-based router may miss or misclassify factual questions.
- The low temperature reduces randomness, but does not guarantee correctness.
- This is a local single-user demo, not an authenticated multi-user production application.
- Questions, selected conversation history, and retrieved document excerpts are sent to Gemini. When automatic Wikipedia lookup is used, the search query is sent to Wikipedia. Avoid confidential documents. Free-tier usage may be subject to Google's data-use terms.
- No API secret or conversation database should be committed to GitHub. The .gitignore covers both.

## 8. Interview explanation

"I built a local chatbot using Streamlit and LangGraph. A rule-based conditional edge automatically selects general chat, PDF Q&A, or Wikipedia-based question answering. Actual Gemini chunks stream through LangGraph custom events. For source-backed answers, each response paragraph must have a real quotation and a source reference, otherwise the app refuses to guess. LangGraph's SQLite checkpointer persists history under internal thread IDs, while users see editable titles stored in a separate chat metadata table."

## References

- [CampusX reference repository](https://github.com/campusx-official/chatbot-in-langgraph)
- [Streamlit chat input](https://docs.streamlit.io/develop/api-reference/chat/st.chat_input)
- [LangGraph streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [Gemini available models](https://ai.google.dev/gemini-api/docs/models)
- [Gemini pricing and free tier](https://ai.google.dev/gemini-api/docs/pricing)
- [Gemini troubleshooting](https://ai.google.dev/gemini-api/docs/troubleshooting)
- [MediaWiki API search](https://www.mediawiki.org/wiki/API:Search)
