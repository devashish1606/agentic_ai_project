# Project overview

Yeh page isliye hai ki aap kisi ko yeh project dikha kar samjha sako. Pehle picture dekho, phir screen ka output, phir files ka connection, ant mein Windows laptop ka setup.

## Ek nazar mein

Aap ek PDF ya TXT rakhte ho. App us file ko chhote cards mein kaat kar is laptop par save karta hai. Jab aap sawal puchte ho, app sirf milte-julte cards nikalta hai aur unhi cards ko OpenAI ko padh kar sunata hai. OpenAI bolta hai. App uske jawab ke saath file ka naam dikhata hai.

OpenAI wahi hai jise aap API key se call karte ho. LangChain us call se pehle file ko cards banata hai aur sahi cards chunta hai.

![Save a file on the left, ask a question on the right. The model only reads the matching cards.](images/project-flow.jpg)

## Screen par kya dikhega

App ka naam screen par **Ask my files** hai. Browser: `http://localhost:8501`.

Sidebar:

- **Add a pdf or txt** aur **Save**
- saved files ke naam
- **New chat**
- neeche ek chhoti line, jaise `1 file · 9 passages`

Neeche message box mein clip icon se PDF ya TXT attach ho sakti hai.

### Sample file se expected jawab

`sample_documents/employee_handbook.txt` upload karo. Yeh nakli company Northwind Labs hai.

| Aap pucho | Jo dikhna chahiye |
| --- | --- |
| What is the annual leave policy? | Full-time employees ko calendar year mein 20 working days. Saath mein source: `employee_handbook.txt` |
| How many casual leaves are allowed? | 8 casual leave days |
| Can I carry them forward? | Annual leave mein se maximum 5 din next year le ja sakte ho, 31 March tak. Casual leave carry forward nahi hoti |
| What is the bonus policy? | `I couldn't find that in your files.` Bonus is file mein likha hi nahi |

Doosra aur teesra sawal **usi chat** mein pucho. **New chat** dabane ke baad "them" ka matlab purani baat se nahi niklega.

## Do raste

```mermaid
flowchart LR
    subgraph saveFile [Pehla rasta: file save]
        pdf[PDF ya TXT]
        read[Text nikalna]
        cards[Chhote cards]
        tags[Har card par number tag]
        drawer[Laptop par drawer]
        pdf --> read --> cards --> tags --> drawer
    end

    subgraph askQuestion [Doosra rasta: sawal]
        q[Aapka sawal]
        pick[Milte julte cards]
        call[OpenAI call]
        ans[Jawab aur file ka naam]
        q --> pick --> call --> ans
        drawer --> pick
    end
```

Pehla rasta tab chalta hai jab aap **Save** dabate ho ya chat box se file bhejte ho. Doosra rasta tab chalta hai jab aap sawal likhte ho. Dono raston mein OpenAI ki key chahiye, kyunki number tag bhi OpenAI banata hai aur jawab bhi OpenAI likhta hai.

## Files ek doosre se kaise judi hain

`app/main.py` screen hai. Woh baaki files ko bulati hai. Koi file seedha screen par nahi likhti, `main.py` ke through chalti hai.

```mermaid
flowchart TD
    main[app/main.py screen]
    settings[config/settings.py]
    loader[document_processing/loader.py]
    chunker[document_processing/chunker.py]
    embed[embeddings/embedding_service.py]
    chroma[vector_store/chroma_store.py]
    retrieve[rag/retriever.py]
    prompts[rag/prompt_templates.py]
    chain[rag/rag_chain.py]
    llm[llm/llm_service.py]
    state[agents/state.py]
    graph[agents/workflow.py]
    memory[memory/conversation_memory.py]

    main --> settings
    main --> loader
    main --> chunker
    main --> embed
    main --> chroma
    main --> graph
    embed --> chroma
    chroma --> retrieve
    retrieve --> graph
    prompts --> chain
    chain --> llm
    llm --> graph
    state --> graph
    memory --> graph
```

Seedha matlab:

1. `settings.py` batati hai key kya hai, model kaun sa hai, drawer kis folder mein hai.
2. `loader.py` file kholti hai.
3. `chunker.py` cards kaat-ti hai.
4. `embedding_service.py` OpenAI se number tag banwati hai.
5. `chroma_store.py` cards drawer mein rakhti hai aur dhoondhti hai.
6. `retriever.py` sawal par top cards laati hai.
7. `prompt_templates.py` woh sentences hain jo OpenAI ko batate hain kya karna hai.
8. `rag_chain.py` un sentences mein cards aur sawal bharke model ko call karti hai.
9. `llm_service.py` OpenAI chat client hai.
10. `state.py` woh tray hai jo teen steps ke beech ghumti hai.
11. `workflow.py` teen steps chalati hai.
12. `conversation_memory.py` is chat ki purani lines yaad rakhti hai.

## Teen steps, jab sawal aata hai

```mermaid
flowchart TD
    startNode[START]
    analyzer[question_analyzer]
    retrieverNode[document_retriever]
    writer[answer_generator]
    endNode[END]

    startNode --> analyzer
    analyzer -->|asli sawal| retrieverNode
    analyzer -->|sirf hello| writer
    retrieverNode --> writer
    writer --> endNode
```

`question_analyzer` dekhta hai: kya yeh pehla sawal hai, kya "them" jaisa agla sawal hai, ya sirf hello. Hello par drawer nahi khulta.

`document_retriever` drawer se cards nikalta hai.

`answer_generator` cards ke saath OpenAI se likhwata hai. Cards na hon to OpenAI ko bulata hi nahi, seedha bol deta hai file mein nahi mila.

## Har file ka kaam

### Screen aur start

| File | Kaam |
| --- | --- |
| `run.py` | Project folder se app start karta hai |
| `app/main.py` | Sidebar, chat, upload, jawab dikhana. Baaki files yahin se bulayi jaati hain |
| `app/config/settings.py` | `.env` padhta hai. Path project folder se banta hai, kisi ek laptop ke user name se nahi |

### File ko cards banana

| File | Kaam |
| --- | --- |
| `app/document_processing/loader.py` | PDF ke pages aur TXT ka text nikalta hai. Sirf filename rakhta hai, poora laptop path nahi |
| `app/document_processing/chunker.py` | Lamba text overlapping cards mein kaat-ta hai. Har card par source, page, chunk id |

### Drawer aur search

| File | Kaam |
| --- | --- |
| `app/embeddings/embedding_service.py` | Text ko numbers mein badalta hai, OpenAI embeddings se |
| `app/vector_store/chroma_store.py` | Cards ko `data/chroma_db` mein rakhta hai. App start par drawer delete nahi hota. Same filename doosri baar save nahi hoti |
| `app/rag/retriever.py` | Sawal ke liye kuch cards laata hai. File hi na ho to alag status |

### OpenAI se baat

| File | Kaam |
| --- | --- |
| `app/rag/prompt_templates.py` | Do instructions: follow-up ko poori search line banao, aur jawab sirf cards se likho |
| `app/rag/rag_chain.py` | Instruction mein sawal aur cards bharke model ko deti hai |
| `app/llm/llm_service.py` | Chat model. Key code mein likhi nahi hoti |

### Steps aur yaad

| File | Kaam |
| --- | --- |
| `app/agents/state.py` | Ek sawal ke dauran shared tray: sawal, cards, jawab, messages |
| `app/agents/workflow.py` | Upar wale teen steps |
| `app/memory/conversation_memory.py` | Har chat ka alag id. Us id ki purani lines, jab tak app chal raha hai |
| `app/utils/helpers.py` | Screen par dikhne wali chhoti lines |
| `app/utils/exceptions.py` | Woh errors jinhe user ko dikhana safe hai. Key unme nahi aati |

### Demo, test, config

| File | Kaam |
| --- | --- |
| `sample_documents/employee_handbook.txt` | Nakli handbook. Demo mein yahi dikhana |
| `tests/` | API key ke bina check: load, cut, search, follow-up, do chats alag |
| `.env.example` | Key ki jagah placeholder. Asli key `.env` mein, GitHub par nahi |
| `requirements.txt` | Jo libraries install hoti hain |
| `data/chroma_db/` | Drawer. GitHub par nahi jaati |
| `data/uploads/` | Upload ki hui files. GitHub par nahi jaati |

## Ek sawal, file se file

"What is the annual leave policy?" likhte hi:

1. `main.py` sawal leti hai.
2. `workflow.py` start hoti hai. `conversation_memory.py` is chat ki purani lines nikalti hai. Pehli baar khaali hoti hain.
3. `question_analyzer` search line wahi sawal rakh deta hai.
4. `retriever.py` `chroma_store.py` se cards mangta hai. Store `embedding_service.py` se sawal ka number tag banwata hai.
5. `llm_service.py` `rag_chain.py` ke through `prompt_templates.py` bharti hai aur OpenAI ko cards deti hai.
6. `main.py` jawab aur `employee_handbook.txt` screen par likhti hai.
7. `conversation_memory.py` yeh sawal aur jawab is chat ke id par rakh leti hai.

Agle sawal "Can I carry them forward?" par step 3 badalta hai. Analyzer purani lines dekh kar search line ko carry-forward wale cards ki taraf modta hai. Phir wahi drawer aur wahi OpenAI.

## Output teen hisso mein

1. **Jawab ki line.** Cards mein jo likha hai, usi se.
2. **File ka naam.** Page ho to page bhi, jaise `Employee_Handbook.pdf (page 2)`.
3. **Sidebar ki ginti.** Kitni files save hain, kitne passages.

Agar file mein topic nahi hai, jawab yeh hota hai: `I couldn't find that in your files.` Us waqt bhi model se general knowledge nahi aani chahiye.

## Teen yaadein

```mermaid
flowchart LR
    screen[Screen ki chat]
    notebook[Is chat ki notebook]
    drawer[Drawer data/chroma_db]
    screen -->|New chat par mit ti hai| gone1[App band, yeh bhi gayab]
    notebook -->|sirf jab tak app chal raha hai| gone2[App band, yeh gayab]
    drawer -->|PDF ka text yahin rehta hai| stays[App band, phir bhi yahin]
```

Screen woh bubbles hain jo aap dekhte ho. Notebook follow-up ke liye hai. Drawer documents ke liye hai. Teeno ek cheez nahi hain.

## Windows laptop par setup

Yeh Capgemini wala Windows laptop hai. Mac ka `.venv` folder copy mat karna. Wahan naya environment banao. Mac par Python 3.15 hai, Windows par 3.12 ya 3.13 use karna. Python 3.15 par Chroma install nahi hota.

### 1. Python lagao

PowerShell kholo aur dekho:

```powershell
python --version
py --version
```

`3.11`, `3.12`, `3.13`, ya `3.14` chahiye. `3.15` ya usse naya ho, to use mat karo.

Python na ho to [python.org/downloads](https://www.python.org/downloads/) se **Python 3.12** apne user ke liye install karo. Installer mein **Add python.exe to PATH** chaalu karo. System Python mat badlo. Admin rights zaroori nahi, agar install "for me" ho.

Nayi PowerShell kholo, phir:

```powershell
py -0p
```

`py -0p` batata hai kaun se Python lage hain. 3.12 ka path dikhna chahiye.

### 2. Git lagao

```powershell
git --version
```

Na ho to [git-scm.com/download/win](https://git-scm.com/download/win) se Git for Windows install karo. Default options theek hain.

### 3. Project lao

```powershell
cd $HOME
git clone <your-repository-url>
cd ai-personal-knowledge-assistant
```

`<your-repository-url>` wahi HTTPS link hai jo GitHub par repo banne ke baad milta hai. Folder ka naam `ai-personal-knowledge-assistant` hona chahiye. Uske andar `requirements.txt` dikhe.

Mac se zip bhej rahe ho to bhi yeh folder kholo. `.venv` aur `.env` zip mein mat daalna.

### 4. Environment banao

Python 3.12 ko naam se chuno, taaki galti se 3.15 na chal jaye:

```powershell
py -3.12 -m venv .venv
```

Agar `py -3.12` na mile aur `python --version` 3.12 dikha raha ho:

```powershell
python -m venv .venv
```

Activate:

```powershell
.venv\Scripts\Activate.ps1
```

Prompt ke aage `(.venv)` dikhe. Ab check:

```powershell
python --version
Get-Command python
```

`Get-Command python` ka path isi project ke `.venv\Scripts\python.exe` par hona chahiye.

Agar activate par execution policy ka error aaye, ek baar yeh chalao, phir activate dubara:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Yeh sirf aapke user ki scripts ki permission hai. Poori machine ka policy change nahi hai.

### 5. Libraries

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Internet chahiye. Company proxy ho to pip ruk sakta hai. Us case mein IT se proxy poochho. Docker ki zaroorat nahi.

`onnxruntime` par "No matching distribution" aaye, to environment galat Python par bana hai. `.venv` hatao aur 3.12 se dubara banao:

```powershell
deactivate
Remove-Item -Recurse -Force .venv
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 6. Key

```powershell
copy .env.example .env
notepad .env
```

Sirf yeh line badlo:

```text
OPENAI_API_KEY=your_api_key_here
```

Apni key paste karo. Baaki lines rehene do:

```text
OPENAI_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
CHROMA_DB_PATH=./data/chroma_db
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
RETRIEVAL_TOP_K=4
```

Notepad save karke band karo. `.env` kabhi `git add` mat karna.

Key badalne ke baad app ko band karke dubara start karna. Purani running app purani key pakde rehti hai.

### 7. Check, phir app

```powershell
pytest -v
streamlit run app/main.py
```

`pytest` key ke bina chalna chahiye. Ant mein passed dikhe.

Browser kholo: [http://localhost:8501](http://localhost:8501).

Port pehle se use ho raha ho:

```powershell
streamlit run app/main.py --server.port 8502
```

Phir `http://localhost:8502`.

Band karne ke liye usi PowerShell mein `Ctrl+C`. Environment se nikalne ke liye:

```powershell
deactivate
```

Agli baar sirf yeh:

```powershell
cd $HOME\ai-personal-knowledge-assistant
.venv\Scripts\Activate.ps1
streamlit run app/main.py
```

### 8. Office network

Upload aur jawab ke liye laptop ko `api.openai.com` tak pahunchna hai. Firewall rok de to app network wali error dikhayega. Tests phir bhi chal sakte hain. Key woh use karo jo aapko office laptop par use karne ki permission ho. Personal key shared machine par mat chhodo agar policy mana karti ho.

### 9. Demo se pehle

1. Sidebar mein API key missing na likha ho.
2. `sample_documents\employee_handbook.txt` save karo. Asli company PDF tab tak mat dikhana jab tak permission na ho.
3. Upar wali table ke teen leave sawal pucho, phir bonus wala sawal.
4. **New chat** dabao. Conversation id screen par nahi dikhti. Nayi chat ka matlab purani lines is sawal mein nahi aayengi. Saved file sidebar mein rahegi.

Drawer khali karke file dubara save karni ho to app band karo, `data\chroma_db` folder delete karo, app start karo, file phir se save karo.
