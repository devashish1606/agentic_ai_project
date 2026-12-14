# AI Personal Knowledge Assistant

A small document assistant you can run on your own laptop. You upload a PDF or TXT file, then ask questions in a chat. The app searches the uploaded text and answers from that text, and it shows which file and page it used.

To explain the whole project to someone, with every file, the flow, and the Windows laptop setup, read [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md).

It is a learning project. It is intentionally one Streamlit app, one LangGraph workflow, and one local Chroma database. It is not a multi-agent platform.

An OpenAI API key and an internet connection are required for embeddings and answers. Tests do not need a key. Docker is not required. A cloud database is not required.

## What problem does it solve?

A long document does not fit comfortably into one chat prompt, and a normal chatbot does not know your file. This app:

1. Reads the file.
2. Splits it into chunks.
3. Stores those chunks so they can be searched by meaning.
4. Puts only the relevant chunks into the prompt.
5. Asks the model to answer from those chunks.
6. Remembers the current conversation so a follow-up question still makes sense.

If the file does not contain the answer, the app says so instead of inventing one.

## Concepts used in this project

### What is an LLM?

A large language model (LLM) predicts the next words in a reply. In this project the LLM is OpenAI's chat model, `gpt-4o-mini` by default. It writes the final answer. It does not search your disk by itself. The app searches first and then gives the model the text it found.

### What is LangChain?

LangChain is a Python library for connecting prompts, models, document loaders, and vector stores. This project uses the current LangChain packages rather than the old `langchain.chains` helpers:

- `langchain-community` document loaders read PDF and TXT files into `Document` objects. LangChain has marked that package as sunset, but `PyPDFLoader` and `TextLoader` are still the loaders that wrap PyPDF and plain text, so this project uses them.
- `langchain-text-splitters` provides `RecursiveCharacterTextSplitter`.
- `langchain-openai` provides `ChatOpenAI` and `OpenAIEmbeddings`.
- `langchain-chroma` saves those documents in ChromaDB.
- `langchain-core` prompts build the messages sent to the model.

`app/rag/rag_chain.py` is a LangChain pipeline: fill a prompt, call the model, read the text.

### What is LangGraph?

LangGraph runs an application as a graph of steps that share one state object. This app has three steps:

1. `question_analyzer`
2. `document_retriever`
3. `answer_generator`

A normal function could call those steps in order. LangGraph is used because the steps are visible, they pass a typed state, a greeting can skip the search, and a checkpointer can reload the earlier messages for one conversation id. That last part is what makes a follow-up question work. There is one workflow, not several agents.

### What are embeddings?

An embedding is a list of numbers that stands for the meaning of a piece of text. "Annual leave" and "holiday balance" can be close as numbers even though the words differ. The app embeds every chunk when you upload a file, and it embeds the question when you ask something. ChromaDB compares those numbers.

The embedding model does not write the answer. The chat model does.

### What is a vector database?

A vector database stores text together with its embedding and metadata, and it can return the closest matches to a new embedding. This project uses ChromaDB on disk, in `data/chroma_db`. Nothing is sent to a hosted database. Restarting the app does not delete this folder.

### What is RAG?

Retrieval-augmented generation means: search first, then generate. The model sees the retrieved paragraphs in its prompt and is told to use only those paragraphs. That is how the answer stays attached to your file.

```text
User question
    -> question analyzer
    -> query embedding
    -> ChromaDB similarity search
    -> prompt that includes the chunks
    -> LLM answer
    -> answer plus source filename and page
```

### What is conversation memory?

Conversation memory is the record of what was said in this chat. It is separate from the documents.

This app keeps three different records:

| Record | Where it lives | What it remembers | After a restart |
| --- | --- | --- | --- |
| Chat on screen | Streamlit `session_state["messages"]` | Bubbles and the sources under them | Gone |
| LangGraph checkpoint | `MemorySaver`, one entry per `thread_id` | Messages and the latest graph state | Gone. Streamlit's Clear cache removes it too |
| Document index | ChromaDB in `data/chroma_db` | Chunk text, embeddings, filename, page | Still there |

`Start new conversation` and `Clear conversation` both create a new `thread_id` and clear the bubbles. The old thread is left unused. Indexed documents stay.

Memory works only during the running app. That is a limit of `MemorySaver`, which stores checkpoints in the process, not in a file.

## Why these technologies

| Piece | Why it is here |
| --- | --- |
| Python 3.11–3.14 | The versions these libraries can install. Python 3.15 has no `onnxruntime` wheel, so ChromaDB cannot be installed there yet. Use a virtual environment. Do not install packages into system Python. |
| Streamlit | A small chat interface without a separate frontend. |
| LangChain | Loaders, splitter, prompts, OpenAI clients, and the Chroma integration. |
| LangGraph | The three-step workflow and per-conversation checkpoints. |
| OpenAI chat model | Writes the answer. |
| OpenAI embeddings | Turns chunks and questions into vectors. |
| ChromaDB | Local similarity search. No Docker and no cloud database. |
| PyPDF | The library `PyPDFLoader` uses to read PDF pages. |
| python-dotenv | Reads `.env` so the API key stays out of the code. |
| pytest | Checks loading, chunking, search, the graph, and memory isolation without a real API key. |

## Architecture

```mermaid
flowchart TD
    user[User in Streamlit]
    upload[Upload PDF or TXT]
    load[Load text and metadata]
    chunk[Split into chunks]
    embed[OpenAI embeddings]
    chroma[ChromaDB on disk]
    question[User question]
    analyzer[question_analyzer]
    retriever[document_retriever]
    generator[answer_generator]
    model[OpenAI chat model]
    screen[Answer and sources]

    upload --> load --> chunk --> embed --> chroma
    user --> question --> analyzer
    analyzer -->|document question| retriever
    analyzer -->|greeting| generator
    retriever --> chroma
    chroma --> generator
    generator --> model --> screen
    memory[MemorySaver for this thread_id] --- analyzer
```

## What happens internally when you ask a question

1. Streamlit appends your message to the on-screen chat.
2. The app calls the LangGraph workflow with that question and the current `thread_id`.
3. LangGraph loads any checkpoint already saved for that thread.
4. `question_analyzer` reads the new question.
   - "Hello" skips the database and returns a short greeting.
   - The first real question is used as the search text.
   - A later question is rewritten into a standalone search query. "Can I carry them forward?" can become a query about carrying annual leave forward, using the earlier turn.
5. `document_retriever` embeds the search query and asks ChromaDB for the closest chunks (`RETRIEVAL_TOP_K`, default 4).
6. If nothing has been uploaded, the app says to upload a file and does not call the chat model.
7. If the search returns no chunks, the app says the information was not found and does not call the chat model.
8. Otherwise `answer_generator` builds a prompt from the chunks, a short window of the conversation, and your question. The prompt tells the model to use only the chunks and to say when the answer is missing.
9. The answer and the source list are saved in the checkpoint and drawn under the reply. Each source shows the filename, the page when the file has pages, and a short snippet.

Uploading a file is a different path. The app saves the file under `data/uploads/`, extracts the text, chunks it, embeds the chunks, and adds them to Chroma. The same filename is rejected the second time so you do not pay to embed it twice. The stored metadata is the filename and page, not your laptop's home directory.

## Project structure

```text
ai-personal-knowledge-assistant/
    app/
        main.py                         Streamlit interface
        config/settings.py              Reads .env and builds paths
        document_processing/loader.py   PDF and TXT extraction
        document_processing/chunker.py  RecursiveCharacterTextSplitter
        embeddings/embedding_service.py OpenAI embeddings
        vector_store/chroma_store.py    Persistent ChromaDB
        rag/retriever.py                Similarity search
        rag/prompt_templates.py         Rewrite prompt and answer prompt
        rag/rag_chain.py                LangChain prompt calls
        agents/state.py                 TypedDict shared by the graph
        agents/workflow.py              LangGraph nodes and edges
        memory/conversation_memory.py   MemorySaver and thread ids
        llm/llm_service.py              ChatOpenAI wrapper
        utils/helpers.py                Safe messages and formatting
        utils/exceptions.py             Errors the UI is allowed to show
    tests/                              pytest, with no real API calls
    sample_documents/                   Fictional handbook you can upload
    data/                               Created locally; the database is not committed
    .env.example
    requirements.txt
    run.py
    pytest.ini
```

A file-by-file explanation in simple Hinglish is in [docs/HINGLISH_WALKTHROUGH.md](docs/HINGLISH_WALKTHROUGH.md).

## Requirements

- Python 3.11, 3.12, 3.13, or 3.14. Python 3.15 cannot install this project yet: ChromaDB depends on `onnxruntime`, and that package has no Python 3.15 wheels. Use 3.12 or 3.13 if you can choose.
- pip, which comes with Python.
- Internet access for `pip install` and, later, for the OpenAI API.
- An OpenAI API key for upload and chat. Tests do not need one.

Check that Python and pip exist before you create a virtual environment.

macOS or Linux:

```bash
python3 --version
python3 -m pip --version
```

Windows PowerShell:

```powershell
python --version
python -m pip --version
```

If `python` is not found on Windows, try `py --version`. Install Python 3.12 or 3.13 from [python.org](https://www.python.org/downloads/) and enable "Add python.exe to PATH" during setup. You do not need administrator rights if you install Python for your own user and create the virtual environment inside this folder.

If `python3` or `python` reports 3.15 or newer, do not use it for this project. Install Python 3.12 or 3.13 for your own user, or use `uv python install 3.12` as shown below. That does not change the system Python.

## Install and run on macOS

Run these commands from the project folder, the folder that contains `requirements.txt`.

```bash
python3 --version
git clone <your-repository-url>
cd ai-personal-knowledge-assistant
```

If `python3 --version` prints 3.11, 3.12, 3.13, or 3.14:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

If it prints 3.15 or newer, install a supported interpreter with uv and create the environment from that:

```bash
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
```

Then, in either case:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and replace `your_api_key_here` with your OpenAI key. Leave the other values as they are unless you want to change the model or the chunk size.

```bash
streamlit run app/main.py
```

Or:

```bash
python run.py
```

The browser opens at `http://localhost:8501`.

Leave the virtual environment with:

```bash
deactivate
```

## Install and run on Windows

Use PowerShell. Run it from the project folder.

```powershell
python --version
git clone <your-repository-url>
cd ai-personal-knowledge-assistant
```

If that version is 3.11, 3.12, 3.13, or 3.14:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If Windows only has Python 3.15, install 3.12 for your user from python.org, then create the environment with the launcher:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

Then, in either case:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

If activation is blocked by execution policy, run this once for your user and then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Edit `.env` in Notepad or VS Code and set `OPENAI_API_KEY`.

```powershell
streamlit run app/main.py
```

Deactivate the virtual environment with:

```powershell
deactivate
```

## Use the app

1. Confirm the sidebar says the API key is configured. It never shows the key.
2. Attach `sample_documents/employee_handbook.txt`, or a PDF or TXT file you are allowed to use, with the clip icon in the message box. The sidebar uploader does the same thing.
3. Send the file. The sidebar shows the filename and the chunk count.
4. Ask: `What is the annual leave policy?`
5. Then, in the same conversation, ask: `Can I carry them forward?`
6. Ask something the file does not contain, such as the bonus policy. The reply should say the information was not found.
7. Click **Start new conversation**. The conversation id changes. The uploaded file remains.

To replace a file that was already indexed, stop the app, delete the `data/chroma_db` folder, start the app, and upload the file again.

Restart the app after you change `.env`. `python-dotenv` does not override a key that the process already loaded.

## Run the tests

From the project folder, with the virtual environment activated:

```bash
pytest -v
```

The tests check:

- TXT and PDF loading, including empty, unsupported, and corrupted files.
- Chunking, overlap, and metadata: filename, page, and chunk id.
- Chroma search, filename filtering, duplicate rejection, and reopening the same folder.
- The graph: sources, follow-up rewriting, separate threads, greetings, and the "not found" path.

Fakes stand in for OpenAI. A missing key is not a test failure.

## Configuration

`.env.example` lists every setting:

```text
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
CHROMA_DB_PATH=./data/chroma_db
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
RETRIEVAL_TOP_K=4
```

`CHUNK_OVERLAP` must be smaller than `CHUNK_SIZE`. Paths are resolved from the project folder, so the code does not contain a home directory or a username.

Chunking exists because one embedding should describe one passage, and the model should see the passages that match the question rather than the whole file. Overlap keeps a sentence that sits on a boundary together with the words next to it. PDF pages stay attached to their chunks, and the page shown in the app is the normal page number, starting at 1.

## Errors you may see

| Situation | What the app does |
| --- | --- |
| Missing API key, or the key is still `your_api_key_here` | Asks you to edit `.env` and restart |
| Invalid API key | Says the key was rejected, without printing the key |
| File is not PDF or TXT | Rejects it |
| Empty file, scanned PDF with no text, or blank PDF | Says there is no readable text |
| Corrupted or password-protected PDF | Says the file could not be read |
| Same filename uploaded again | Warns that it is already indexed |
| No upload yet | Says to upload a file, and does not call the chat model |
| No close chunks | Says the information was not found |
| Timeout, network failure, or rate limit | Gives a short message and leaves the traceback in the terminal |
| Vector database cannot be opened | Says the database is unavailable |

The interface does not print API keys, raw request headers, or your home directory.

## How to explain this project to your manager

You can use this as a two-minute demo script. Upload `sample_documents/employee_handbook.txt` before you start, or do that upload on screen.

> I built a personal knowledge assistant. I upload a document, and then I ask questions in plain language. The answer has to come from that document.
>
> When I upload the file, the app reads the text, splits it into smaller chunks, and turns each chunk into an embedding, which is a numeric form of its meaning. Those embeddings are stored in a local Chroma database on this laptop. No separate database server is required.
>
> When I ask "What is the annual leave policy?", a small LangGraph workflow runs three steps. It prepares the question, searches the local database for the closest chunks, and then asks the language model to answer using only those chunks. The reply shows the filename and the page.
>
> I can then ask "Can I carry them forward?" without repeating the whole topic. The workflow rewrites that follow-up using the conversation so far, searches again, and answers. The conversation memory and the document database are different things. The documents stay on disk. The chat memory lasts for this running session.
>
> If I ask for a policy that is not in the file, the assistant says the information was not found. It is not supposed to guess. The same project runs from a virtual environment on macOS or Windows: clone the repo, install `requirements.txt`, add an API key, and start Streamlit.

Then ask the three sample questions, and one question the handbook does not answer.

## Ten interview questions

**1. Why not paste the whole PDF into the prompt?**

The file can be longer than the model's context, it costs more, and the model is more likely to mix up distant sections. Retrieval sends only the few chunks that are close to the question. In this app that number is `RETRIEVAL_TOP_K`.

**2. Why chunk the document, and why use overlap?**

An embedding represents one block of text. A whole handbook is too broad to match a specific question. `RecursiveCharacterTextSplitter` in `app/document_processing/chunker.py` cuts on paragraphs and sentences first, with `CHUNK_SIZE` and `CHUNK_OVERLAP`. Overlap keeps a sentence that crosses the cut.

**3. What is stored in ChromaDB?**

The chunk text, its embedding, and metadata: `source` (the filename), `page` when the file has pages, and `chunk_id`. The app stores the filename, not an absolute path, so the index is not tied to one laptop user name.

**4. Why does the database survive a restart?**

`ChromaStore.create` opens `CHROMA_DB_PATH` with LangChain's persistent Chroma client. It never calls `delete_collection`. A test reopens the same folder and checks that the chunk is still there.

**5. How do you stop the same file from being embedded twice?**

Before adding chunks, the store looks up metadata `source`. If that filename exists, it raises `DuplicateDocumentError` and the UI explains how to rebuild the index by deleting `data/chroma_db`.

**6. Why LangGraph instead of three function calls?**

The three steps share a `TypedDict` state. `add_messages` appends to the conversation instead of overwriting it. A conditional edge sends greetings straight to the answer node. `MemorySaver` plus `thread_id` reloads the right conversation on the next call. A single function can do the steps, but it would not give you that checkpointing.

**7. What is the difference between the chat history, the checkpoint, and Chroma?**

The Streamlit list is what you see, including source snippets. `MemorySaver` is the graph state for one `thread_id`, and it is lost when the process stops. Chroma is the document index on disk. Follow-up questions use the checkpoint. Facts must still come from retrieved chunks, not from the earlier answer alone. The answer prompt says that.

**8. How does "Can I carry them forward?" work?**

On the first question there is no earlier turn, so the analyzer searches the question as written. On the next question, `question_analyzer` sends the previous messages and the new question through a rewrite prompt. The retriever searches the rewritten query. The answer prompt also sees a short history so the reply can stay on the same topic. Two threads are stored separately; the test `test_conversations_do_not_share_memory` checks that.

**9. How do you reduce hallucinations?**

If there are no documents, or the search returns nothing, the answer node returns a fixed sentence and does not call the model. If chunks are found, the prompt forbids outside knowledge and tells the model the exact sentence to use when the context is insufficient. The UI still shows the chunks that were retrieved when the model does answer.

**10. What is portable about this project, and what still depends on the network?**

The code uses `pathlib` and paths relative to the project root. Secrets are only in `.env`, which is gitignored. The virtual environment is local. Chroma and uploads stay on the machine. The part that is not portable without credentials is the OpenAI call: embeddings and chat need `OPENAI_API_KEY` and internet access. Tests mock those calls.

## Upload this project to GitHub

Create an empty repository on GitHub. Do not add a README there if you want this README to be the one that is pushed.

From the project folder:

```bash
git init
git add .
git status
```

`git status` must not list `.env`, `.venv/`, `data/chroma_db/`, or `data/uploads/`. If it does, do not commit. Fix `.gitignore` first.

```bash
git commit -m "Add a local document assistant with RAG and conversation memory"
git branch -M main
git remote add origin <your-repository-url>
git push -u origin main
```

The fictional handbook in `sample_documents/` is safe to commit. A real policy document is not, unless you are allowed to publish it.

## Capgemini laptop checklist

Use this after you clone the repository on the office laptop.

- [ ] Install Python 3.12 or 3.13 for your user if `python --version` or `python3 --version` is missing, older than 3.11, or 3.15 or newer. Do not change the system Python. Python 3.15 cannot install ChromaDB yet.
- [ ] Confirm `git` works, then clone the repository.
- [ ] `cd` into `ai-personal-knowledge-assistant`.
- [ ] Create and activate `.venv` with the macOS or Windows commands above.
- [ ] `pip install -r requirements.txt`
- [ ] `copy .env.example .env` on Windows, or `cp .env.example .env` on macOS.
- [ ] Put an API key you are allowed to use into `.env`. Do not paste a personal key into a shared machine if that breaks your policy, and do not commit `.env`.
- [ ] Confirm the laptop can reach the OpenAI API. A corporate firewall can block `api.openai.com`. If it does, the interface will show a network error. The tests can still run.
- [ ] `pytest -v`
- [ ] `streamlit run app/main.py`
- [ ] Upload `sample_documents/employee_handbook.txt`, not an internal document, unless you have permission.
- [ ] Ask the leave questions, then a question the file cannot answer.
- [ ] Before you leave the machine, close the app. The key remains only in `.env`.

## Troubleshooting

**`python` or `python3` is not recognized.** Install Python 3.11+ and open a new terminal so PATH refreshes.

**`pip` installs into the wrong Python.** Activate the virtual environment first. `which python` on macOS, or `Get-Command python` on Windows, should point inside `.venv`.

**Windows will not activate the virtual environment.** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then `.venv\Scripts\Activate.ps1` again.

**`No matching distribution` for `onnxruntime`.** You are on Python 3.15 or newer. ChromaDB cannot install there yet. Create the virtual environment with Python 3.12 or 3.13, as shown in the install sections.

**The app says the API key is missing.** `.env` must sit next to `requirements.txt`. The variable name is `OPENAI_API_KEY`. Restart Streamlit after saving the file.

**The key is rejected.** Create a new key in the OpenAI dashboard and replace the value. The old value may be revoked. The app will not print the key back to you.

**Port 8501 is already in use.** Stop the other Streamlit process, or run `streamlit run app/main.py --server.port 8502`.

**A PDF uploads but has no text.** The loader can read text PDFs. A scan that is only an image has no text layer. Export a text PDF or add a TXT file.

**Answers from an old copy of a file.** The same filename is skipped on purpose. Delete `data/chroma_db` while the app is stopped, then upload again.

**The follow-up forgot the topic.** It only remembers the thread on screen, and only until the app process stops. Start from the first question again in the same conversation. A new conversation id does not see the old one.

**Module not found.** Start commands from the project root, with the virtual environment activated. `streamlit run app/main.py` and `python run.py` both do that.
