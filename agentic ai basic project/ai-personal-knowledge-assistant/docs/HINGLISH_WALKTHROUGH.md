# Project walkthrough in simple Hinglish

Yeh file aapke padhne ke liye hai, taaki aap GitHub se project clone karne ke baad bhi har file samajh sako. Manager ko English README dikhana. Yeh explanation aapke liye hai.

## Yeh project karta kya hai?

Aap ek PDF ya TXT file upload karte ho. App us file ka text nikalta hai, chhote tukdon (chunks) mein todta hai, har tukde ka embedding banata hai, aur ChromaDB mein save karta hai.

Phir aap sawal puchte ho. App us sawal ke meaning ke kareeb wale tukde dhundhta hai, aur unhi tukdon se jawab likhwata hai. Agar file mein jawab nahi hai, to app bolta hai ki information nahi mili. Woh apne hisaab se policy invent nahi karta.

Example: `employee_handbook.txt` upload karo, phir pucho "What is the annual leave policy?" Uske baad same chat mein pucho "Can I carry them forward?" Doosra sawal pehle wale topic ko yaad rakhta hai.

## Data ka flow, seedha

Upload ka flow:

1. `app/main.py` file ko `data/uploads/` mein save karta hai.
2. `loader.py` PDF/TXT se text nikalta hai. Filename aur page number metadata mein rakhta hai.
3. `chunker.py` lamba text chhote overlapping tukdon mein todta hai.
4. `embedding_service.py` OpenAI se har tukde ke numbers banwata hai.
5. `chroma_store.py` text, numbers, aur metadata disk par save karta hai.

Sawal ka flow:

1. Aap chat mein sawal likhte ho.
2. `workflow.py` ka pehla node, `question_analyzer`, sawal ko dekhta hai.
3. Agar yeh follow-up hai, to woh purani baat se sawal ko poora search query bana deta hai.
4. `document_retriever` ChromaDB se kareebi tukde lata hai.
5. `answer_generator` un tukdon ke saath LLM se jawab likhwata hai.
6. Screen par jawab aur source filename/page dikhte hain.

## Teen alag yaadein hain, inhe mix mat karna

1. **Screen ki history.** `st.session_state["messages"]`. Yeh woh bubbles hain jo aap dekhte ho, sources ke saath. App band hote hi gayab.
2. **LangGraph ki memory.** `MemorySaver` ek `thread_id` ke saath messages yaad rakhta hai. Isi se "them" ka matlab pichhle sawal se nikalta hai. Yeh bhi sirf jab tak app chal raha hai.
3. **ChromaDB.** Uploaded documents yahan rehte hain, `data/chroma_db` folder mein. App restart ke baad bhi rehte hain.

Nayi conversation ka button naya `thread_id` banata hai. Purani chat us screen se hat jaati hai. Documents delete nahi hote.

## File by file

### `run.py`

Streamlit ko project folder se start karta hai. `python run.py` aur `streamlit run app/main.py` dono chalenge.

### `app/main.py`

Poora UI yahin hai. Sidebar mein upload, document list, new conversation, aur status hai. Beech mein chat hai.

Yeh file teenon cheezon ko jodti hai: settings, Chroma store, aur LangGraph. API key missing ho to yeh clearly bolti hai. Key kabhi screen par nahi aati.

`st.cache_resource` isliye hai kyunki Streamlit har click par script dubara chalata hai. Naya MemorySaver har baar banta, to chat turant bhool jaati.

### `app/config/settings.py`

`.env` padhta hai. Model ka naam, chunk size, overlap, kitne chunks retrieve karne hain, aur database ka path. Path project folder se relative hai, isliye doosre laptop par `/Users/mac` jaisa path code mein nahi hai.

### `app/document_processing/loader.py`

LangChain ke `PyPDFLoader` aur `TextLoader` use karta hai. PDF ka har page alag document banta hai. Page number 1 se dikhaya jata hai, kyunki PyPDF andar 0 se ginata hai. Metadata mein sirf filename jaata hai, poora laptop path nahi.

Khali file, kharab PDF, ya password-protected PDF par saaf error aata hai.

### `app/document_processing/chunker.py`

`RecursiveCharacterTextSplitter` use karta hai. Chunking isliye zaroori hai kyunki poori kitaab ka ek embedding bahut dhundhla hota hai, aur poori kitaab har sawal par model ko bhejna mehnga aur kam useful hai. Overlap isliye hai taaki beech mein kati hui line ka context na kho jaye.

Har chunk par `source`, `page` (agar hai), aur `chunk_id` rehta hai.

### `app/embeddings/embedding_service.py`

Embedding ka matlab: text ko numbers ki list mein badalna, taaki meaning se search ho sake. Same words honi zaroori nahi. OpenAI ka `text-embedding-3-small` default hai. Error aaye to user ko safe message milta hai, key nahi.

### `app/vector_store/chroma_store.py`

Local Chroma database. App start par database delete nahi hoti. Same filename dubara add nahi hoti, taaki galti se do baar embedding paise na lagen. Search similarity se hoti hai. Zarurat par ek filename par filter bhi hai.

### `app/rag/retriever.py`

Sawal leta hai aur top chunks lautata hai. Agar kuch upload hi nahi hua, status `no_documents` hai. Agar search khali hai, status `no_matches` hai.

### `app/rag/prompt_templates.py` aur `app/rag/rag_chain.py`

Yahan LangChain ka prompt hai. Do prompts hain:

- Follow-up sawal ko standalone search query banana.
- Jawab sirf retrieved text se likhna, aur na mile to wahi fixed sentence bolna.

`rag_chain.py` prompt bharta hai, model ko call karta hai, aur text nikalta hai. Yeh LangChain expression hai: prompt, phir model.

### `app/llm/llm_service.py`

`ChatOpenAI` yahan banta hai. Key argument se aati hai, code mein likhi nahi hai. Temperature 0 hai taaki demo stable rahe. Tests fake client bhejte hain, isliye unhe asli key nahi chahiye.

### `app/agents/state.py`

Graph ki shared state. `messages` par `add_messages` laga hai, isliye nayi message purani list ke peeche judti hai, replace nahi hoti. Baaki fields, jaise answer aur sources, nayi value se replace hoti hain.

### `app/agents/workflow.py`

Yeh project ka agentic hissa hai. Teen nodes:

1. `question_analyzer`
2. `document_retriever`
3. `answer_generator`

Flow:

```text
START -> question_analyzer -> document_retriever -> answer_generator -> END
```

Greeting par retrieval skip ho jata hai. Yeh chhota conditional route hai, extra agents nahi.

LangGraph isliye hai kyunki state nodes ke beech rehti hai, greeting alag raste se ja sakti hai, aur `MemorySaver` `thread_id` se purani baat wapas laata hai. Sirf teen function calls se checkpoint memory itni saaf nahi milti.

### `app/memory/conversation_memory.py`

`MemorySaver` banata hai aur har conversation ke liye naya `thread_id` deta hai. Do threads ki baatein mix nahi hoti. Yeh memory disk par nahi likhti. App band, memory gayab. Documents Chroma mein reh jaate hain.

### `app/utils/helpers.py` aur `exceptions.py`

User ko dikhne wale messages aur safe errors. API key, raw headers, ya aapka home path UI par nahi aata.

### `tests/`

`pytest -v` asli OpenAI call nahi karta. Loader, chunker, Chroma (fake embeddings ke saath), graph, aur do conversations ki alag memory check hoti hai.

### `sample_documents/employee_handbook.txt`

Nakli company Northwind Labs ki leave policy. Demo ke liye yahi upload karna. Asli company document commit mat karna.

## LangChain, LangGraph, RAG, Chroma, memory — ek saath

- **LangChain** parts jodta hai: loader, splitter, prompt, OpenAI client, Chroma adapter.
- **LangGraph** un parts ko teen steps aur memory ke saath chalata hai.
- **RAG** matlab pehle dhundho, phir likho. Model ko sirf dhunde hue tukde dikhao.
- **ChromaDB** woh jagah hai jahan tukde aur unke embeddings rehte hain.
- **Conversation memory** sirf is chat ki baatein hai. Woh knowledge base nahi hai.

Agar aap sirf Chroma hata do, to app ko aapka document nahi pata. Agar aap sirf memory hata do, to har sawal alag lagega aur "them" ka matlab kho jayega. Dono chahiye, aur dono alag kaam karte hain.

## Demo se pehle 30 second

1. `.env` mein key ho, aur app restart ho.
2. Sample handbook upload ho chuka ho.
3. Pehle leave policy pucho, phir "Can I carry them forward?"
4. Phir koi aisi cheez pucho jo file mein nahi hai, jaise bonus. App ko "not found" bolna chahiye.
5. Sidebar mein conversation id aur chunk count dikha dena. Yeh batata hai ki memory aur database alag hain.
