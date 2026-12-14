# AI Personal Knowledge Assistant — पूरा आर्किटेक्चर और कोड डीप-डाइव गाइड

यह डॉक्यूमेंट आपके पूरे प्रोजेक्ट को **शुरुआत से लेकर कोड की गहराई तक** समझाने के लिए बनाया गया है — ताकि आपको यह बिल्कुल साफ़ हो जाए कि कौन-सी फ़ाइल क्या काम करती है, फ़ाइलें आपस में कैसे जुड़ी हैं, डेटा और OpenAI API कैसे काम करते हैं, और इसमें **Agentic AI + RAG** कैसे चल रहा है।

---

## 1. Big Picture: यह प्रोजेक्ट असल में करता क्या है?

आम ChatGPT या कोई भी सामान्य AI मॉडल आपके कंप्यूटर पर रखी प्राइवेट PDF या TXT फ़ाइलों को नहीं पढ़ सकता। अगर आप पूरी 100 पेज की PDF सीधे ChatGPT के प्रॉम्प्ट में डाल दें, तो:
1. टोकन लिमिट भर सकती है या API का खर्च बहुत बढ़ सकता है।
2. मॉडल बीच की बातें भूल सकता है या **Hallucination** (मनगढ़ंत जवाब बनाना) कर सकता है।

आपका यह प्रोजेक्ट (**Ask my files**) इस समस्या को **RAG (Retrieval-Augmented Generation)** + **LangGraph Agentic Workflow** से हल करता है:
- पहले आप एक PDF या TXT फ़ाइल अपलोड करते हैं -> ऐप उसे छोटे-छोटे **Chunks** में तोड़कर उनके **Embeddings** (अर्थ को दर्शाने वाले नंबरों की लिस्ट) बनाता है और आपके ही लैपटॉप पर **ChromaDB** में सेव कर लेता है।
- फिर जब आप चैट में कोई सवाल पूछते हैं -> एक **3-Step LangGraph Workflow** चलता है जो आपके पुराने सवालों (Memory) को समझकर सही टुकड़े ढूँढता है और OpenAI से **सिर्फ़ उन्हीं टुकड़ों के आधार पर** सटीक जवाब और फ़ाइल/पेज का सोर्स दिखाता है।

![Complete System & File Architecture](images/architecture_overview.png)

---

## 2. Agentic AI का बेसिक और इस प्रोजेक्ट में इसका रोल (Deep Explanation)

आपको Agentic AI का बेसिक आइडिया है — आइए देखते हैं कि एक **Normal Script**, **Simple RAG**, और **इस प्रोजेक्ट के LangGraph Workflow** में क्या फ़र्क है:

| तरीका | कैसे काम करता है? | समस्या / सीमा | आपका प्रोजेक्ट क्या अलग करता है? |
| :--- | :--- | :--- | :--- |
| **Normal Chatbot** | सवाल सीधे LLM को भेजा जाता है | आपके प्राइवेट डॉक्यूमेंट्स नहीं जानता, मनगढ़ंत जवाब दे सकता है | डॉक्यूमेंट सर्च के बिना जवाब नहीं देता |
| **Simple RAG Function** | सवाल -> Vector DB सर्च -> LLM को भेज दो | Follow-up सवाल (*"Can I carry them forward?"*) और *"Hello"* जैसी ग्रीटिंग में फँस जाता है | **LangGraph StateGraph** से हर सवाल पर स्मार्ट निर्णय (Routing) लेता है |
| **Multi-Agent Swarm** | कई अलग-अलग एजेंट्स (Researcher, Writer आदि) | छोटे लोकल डॉक्यूमेंट असिस्टेंट के लिए ज़रूरत से ज़्यादा जटिल और धीमा | इसमें **1 Single Stateful Agentic Workflow** है (जैसा [workflow.py](../app/agents/workflow.py#L1-L14) में साफ़ लिखा है) |

### इस प्रोजेक्ट को "Agentic Workflow" क्यों कह सकते हैं?
[workflow.py](../app/agents/workflow.py#L37-L150) में एक **State Machine (Graph)** चलती है जिसमें तीन मुख्य गुण हैं:
1. **Shared State (`GraphState`)**: हर स्टेप (Node) एक साझा मेमोरी ऑब्जेक्ट पढ़ता और अपडेट करता है ([state.py](../app/agents/state.py#L18-L34))।
2. **Conditional Decision / Routing (`route_after_analysis`)**: एजेंट खुद तय करता है कि यूज़र का मैसेज ग्रीटिंग है (जैसे *"hi"*, *"thanks"*) तो डेटाबेस सर्च **स्किप** कर दे, और असली सवाल है तो **Query Rewrite** करके डेटाबेस सर्च करे।
3. **Thread-based Checkpointing (`MemorySaver`)**: हर चैट का एक `thread_id` होता है। अगर आपने पहले पूछा *"What is the annual leave policy?"* और फिर पूछा *"Can I carry them forward?"*, तो पहला नोड पुरानी बातचीत पढ़कर *"them"* का मतलब समझता है और उसे एक नए पूरे सर्च सवाल में बदल देता है।

```mermaid
stateDiagram-v2
    [*] --> question_analyzer : User asks question + thread_id
    question_analyzer --> answer_generator : Greeting या Empty/Error (needs_retrieval = False)
    question_analyzer --> document_retriever : Real Question (needs_retrieval = True)
    document_retriever --> answer_generator : Top-K Chunks या no_documents/no_matches
    answer_generator --> [*] : Final Answer + Sources saved in Checkpoint
```

---

## 3. End-to-End Data Flow: डेटा कैसे और कहाँ से गुज़रता है?

इस पूरे प्रोजेक्ट में डेटा के **दो बिल्कुल अलग रास्ते (Tracks)** हैं। नीचे दिए गए इन्फोग्राफिक में दोनों ट्रैक और उनमें होने वाले सभी **OpenAI API Hits** साफ़ दिखाए गए हैं:

![End-to-End Data Flow and API Calls](images/data_flow_pipelines.jpg)

### Track 1: जब आप फ़ाइल Upload करते हैं (Indexing Pipeline)

यह रास्ता तब चलता है जब आप साइडबार में **Save** दबाते हैं या चैट बॉक्स में क्लिप आइकन से PDF/TXT भेजते हैं:

1. **Validation ([main.py](../app/main.py#L161-L187))**:
   - `safe_filename()` जांचता है कि फ़ाइल `.pdf` या `.txt` ही हो और पाथ सुरक्षित हो।
   - फ़ाइल खाली (`0 bytes`) न हो और `20 MB` (`MAX_UPLOAD_BYTES`) से बड़ी न हो।
   - `store.has_source(filename)` चेक करता है कि कहीं यह फ़ाइल पहले से ChromaDB में सेव तो नहीं है (ताकि दोबारा Embedding API के पैसे खर्च न हों)।
2. **Disk Save**: फ़ाइल की कॉपी `data/uploads/<filename>` में सेव की जाती है (अगर आगे कोई एरर आए तो `destination.unlink()` करके उसे डिलीट कर दिया जाता है)।
3. **Text Extraction ([loader.py](../app/document_processing/loader.py#L30-L75))**:
   - `.pdf` के लिए `PyPDFLoader` चलता है (हर पेज एक अलग `Document` बनता है, और 0-based page नंबर में `+ 1` जोड़कर 1-based बनाया जाता है)।
   - `.txt` के लिए `TextLoader(..., encoding="utf-8")` चलता है।
   - मेटाडेटा में **सिर्फ़ फ़ाइल का नाम (`source`)** रखा जाता है, आपके लैपटॉप का पूरा पाथ नहीं (ताकि प्रोजेक्ट पोर्टेबल रहे)।
4. **Chunking ([chunker.py](../app/document_processing/chunker.py#L18-L60))**:
   - `RecursiveCharacterTextSplitter` टेक्स्ट को `CHUNK_SIZE = 1000` अक्षरों के टुकड़ों में बाँटता है, जिसमें `CHUNK_OVERLAP = 200` अक्षरों का ओवरलैप रहता है।
   - **Overlap क्यों?** ताकि कोई ज़रूरी वाक्य अगर दो टुकड़ों के बॉर्डर पर कट रहा हो, तो उसका संदर्भ (context) न टूटे।
   - हर टुकड़े को एक यूनिक ID मिलती है: `<filename>::chunk::<index>`।
5. **Embedding + Local Storage ([embedding_service.py](../app/embeddings/embedding_service.py#L19-L55) -> [chroma_store.py](../app/vector_store/chroma_store.py#L84-L103))**:
   - यहाँ **API Hit #1** होती है: OpenAI का `text-embedding-3-small` मॉडल हर chunk के टेक्स्ट को एक **Vector** (फ़्लोटिंग-पॉइंट नंबरों की लिस्ट) में बदलता है।
   - `ChromaStore.add_documents()` उस टेक्स्ट + वेक्टर + मेटाडेटा (`source`, `page`, `chunk_id`, `start_index`) को आपके लोकल फ़ोल्डर `data/chroma_db/` में हमेशा के लिए सेव कर देता है (Cosine Similarity इंडेक्स के साथ)। अगर अपलोड के बीच कोई एरर आ जाए तो `delete_source()` से रोलबैक भी होता है।

```mermaid
flowchart LR
    A["PDF / TXT Upload"] --> B["loader.py<br/>Text + 1-based Page"]
    B --> C["chunker.py<br/>1000 chars, 200 overlap"]
    C --> D["embedding_service.py<br/>OpenAI text-embedding-3-small"]
    D --> E["chroma_store.py<br/>data/chroma_db/ SQLite + HNSW"]
```

---

### Track 2: जब आप सवाल पूछते हैं (Question Answering Sequence)

नीचे दिया गया Sequence Diagram दिखाता है कि चैट में Enter दबाने से लेकर स्क्रीन पर सोर्स के साथ जवाब आने तक एक-एक कॉल किस क्रम में चलती है:

```mermaid
sequenceDiagram
    actor User as यूज़र (Browser)
    participant UI as app/main.py (Streamlit)
    participant Graph as workflow.py (LangGraph)
    participant Mem as MemorySaver (RAM)
    participant LLM as llm_service.py (gpt-4o-mini)
    participant Ret as retriever.py + chroma_store.py
    participant Emb as OpenAI Embeddings API

    User->>UI: सवाल लिखता है (जैसे "Can I carry them forward?")
    UI->>Graph: ask(graph, question, thread_id)
    Graph->>Mem: thread_id से पिछली बातचीत लोड करो
    Mem-->>Graph: पिछला Human + AI मैसेज वापस मिला

    rect rgb(245, 243, 255)
        Note over Graph,LLM: Node 1: question_analyzer
        Graph->>Graph: is_greeting(question)? -> False
        Graph->>Graph: history मौजूद है? -> Yes
        Graph->>LLM: rewrite_question(question, history) [API HIT #2]
        LLM-->>Graph: "annual leave carry forward policy"
    end

    rect rgb(240, 253, 250)
        Note over Graph,Emb: Node 2: document_retriever
        Graph->>Ret: retrieve(standalone_question, top_k=4)
        Ret->>Emb: embed_query(standalone_question) [API HIT #3]
        Emb-->>Ret: Query Vector
        Ret->>Ret: ChromaDB Cosine Similarity Search (Top-4)
        Ret-->>Graph: 4 सबसे करीब Chunks + Metadata
    end

    rect rgb(255, 247, 237)
        Note over Graph,LLM: Node 3: answer_generator
        Graph->>LLM: answer_question(question, chunks, last 8 msgs) [API HIT #4]
        LLM-->>Graph: Grounded Answer (सिर्फ chunks के आधार पर)
    end

    Graph->>Mem: नया AIMessage + sources Checkpoint में सेव
    Graph-->>UI: {answer, sources}
    UI-->>User: जवाब + File Name & Page Snippet दिखाता है
```

---

## 4. API कैसे और कब हिट होती है? (OpenAI API Complete Map)

इस प्रोजेक्ट में OpenAI की तरफ़ **सिर्फ़ दो ही API Endpoints** जाते हैं — और वह भी सीधे नहीं, बल्कि LangChain के `OpenAIEmbeddings` और `ChatOpenAI` wrappers के ज़रिए। आइए देखें कि किस एक्शन पर कितनी बार API हिट होती है:

| एक्शन / स्टेप | कौन-सी फ़ाइल कॉल करती है? | कौन-सा OpenAI मॉडल? | कब API हिट **होती** है? | कब API हिट **नहीं** होती (बचत)? |
| :--- | :--- | :--- | :--- | :--- |
| **फ़ाइल Upload करना** | [embedding_service.py](../app/embeddings/embedding_service.py#L27-L33) | `text-embedding-3-small` | जब नई PDF/TXT के chunks ChromaDB में जुड़ते हैं | जब फ़ाइल का नाम पहले से ChromaDB में मौजूद हो (`DuplicateDocumentError`), या फ़ाइल खाली/गलत फॉर्मेट की हो |
| **Follow-up Rewrite** | [llm_service.py](../app/llm/llm_service.py#L43-L48) -> [rag_chain.py](../app/rag/rag_chain.py#L15-L22) | `gpt-4o-mini` (`temperature=0`) | **सिर्फ़ तब** जब चैट में पहले से इतिहास (`history`) हो | चैट के **पहले सवाल** पर और **Greetings** (*hi/hello/thanks*) पर यह कॉल स्किप हो जाती है |
| **Question Embedding** | [chroma_store.py](../app/vector_store/chroma_store.py#L105-L120) -> `SafeOpenAIEmbeddings.embed_query()` | `text-embedding-3-small` | हर नॉन-ग्रीटिंग सवाल पर (अगर DB में chunks मौजूद हैं) | जब DB में `chunk_count() == 0` हो, या सवाल ग्रीटिंग हो |
| **Final Answer** | [llm_service.py](../app/llm/llm_service.py#L50-L55) -> [rag_chain.py](../app/rag/rag_chain.py#L25-L33) | `gpt-4o-mini` (`temperature=0`) | सिर्फ़ तब जब `document_retriever` को कम से कम 1 chunk मिले (`status == "ok"`) | अगर कोई फ़ाइल अपलोड न हो (`no_documents`), या कोई मैच न मिले (`no_matches`), या ग्रीटिंग हो — तब ऐप फिक्स्ड मैसेज लौटाता है और LLM कॉल बचा लेता है! |

> [!IMPORTANT]
> **API Key की सुरक्षा कैसे होती है?**
> आपकी `OPENAI_API_KEY` सिर्फ़ `.env` फ़ाइल में रहती है जिसे [settings.py](../app/config/settings.py#L63-L80) लोड करता है। अगर कोई नेटवर्क एरर, रेट लिमिट या गलत की (Invalid Key) का एरर आए, तो [helpers.py](../app/utils/helpers.py#L148-L179) का `public_api_error()` उसे साफ़ यूज़र-फ़्रेंडली मैसेज में बदल देता है ताकि स्क्रीन पर कभी भी API key या raw headers प्रिंट न हों।

---

## 5. हर फ़ाइल का पूरा हिसाब: कौन-सी फ़ाइल क्यों है और किससे जुड़ी है?

नीचे दिया गया Dependency Graph और उसके बाद की तालिका बताती है कि `app/` फ़ोल्डर की हर फ़ाइल क्यों बनाई गई है:

```mermaid
flowchart TD
    run["run.py (Launcher)"] --> main["app/main.py (Streamlit UI)"]
    main --> settings["app/config/settings.py (.env)"]
    main --> loader["document_processing/loader.py"]
    main --> chunker["document_processing/chunker.py"]
    main --> embed["embeddings/embedding_service.py"]
    main --> chroma["vector_store/chroma_store.py"]
    main --> memory["memory/conversation_memory.py"]
    main --> workflow["agents/workflow.py (LangGraph)"]

    embed --> chroma
    chroma --> retriever["rag/retriever.py"]
    retriever --> workflow
    state["agents/state.py"] --> workflow
    memory --> workflow
    prompts["rag/prompt_templates.py"] --> chain["rag/rag_chain.py"]
    chain --> llm["llm/llm_service.py"]
    llm --> workflow

    helpers["utils/helpers.py"] -.-> main
    helpers -.-> workflow
    helpers -.-> llm
    helpers -.-> embed
    exceptions["utils/exceptions.py"] -.-> settings
    exceptions -.-> loader
    exceptions -.-> chroma
```

### फ़ाइल-दर-फ़ाइल डीप एक्सप्लेनेशन

#### A. Entry & Configuration Layer
1. **[run.py](../run.py#L10-L18)**
   - **काम**: प्रोजेक्ट का एंट्री-पॉइंट। आप `python run.py` चलाएँ तो यह अपने आप वर्तमान Python से `streamlit run app/main.py` को प्रोजेक्ट रूट डायरेक्टरी से लॉन्च कर देता है।
2. **[app/main.py](../app/main.py#L42-L274)**
   - **काम**: पूरा यूज़र इंटरफ़ेस (Streamlit)। साइडबार में फ़ाइल अपलोड, सेव की गई फ़ाइलों की लिस्ट, **New chat** बटन और बीच में चैट विंडो बनाता है।
   - **खास कोड (`@st.cache_resource`)**: चूँकि Streamlit हर क्लिक या मैसेज पर पूरी Python स्क्रिप्ट दोबारा चलाता है, `_get_checkpointer()` और `_get_store()` पर `@st.cache_resource` लगाया गया है ताकि MemorySaver और ChromaDB कनेक्शन हर री-रन पर रीसेट न हों।
3. **[app/config/settings.py](../app/config/settings.py#L37-L88)**
   - **काम**: `python-dotenv` से `.env` फ़ाइल पढ़कर एक immutable (frozen) `Settings` dataclass बनाता है।
   - **डिफ़ॉल्ट वैल्यूज़**: `OPENAI_MODEL=gpt-4o-mini`, `EMBEDDING_MODEL=text-embedding-3-small`, `CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200`, `RETRIEVAL_TOP_K=4`, `CHROMA_DB_PATH=./data/chroma_db`।

#### B. Document Processing & Vector Storage Layer
4. **[app/document_processing/loader.py](../app/document_processing/loader.py#L30-L75)**
   - **काम**: `PyPDFLoader` और `TextLoader` का उपयोग करके PDF/TXT से साफ़ टेक्स्ट निकालता है और `Document` ऑब्जेक्ट बनाता है। लॉक किए गए, खाली या स्कैन किए हुए इमेज-PDF पर `EmptyDocumentError` या `DocumentLoadError` देता है।
5. **[app/document_processing/chunker.py](../app/document_processing/chunker.py#L18-L60)**
   - **काम**: `RecursiveCharacterTextSplitter` से टेक्स्ट को पैराग्राफ़ -> लाइन -> शब्द के क्रम में तोड़ता है, ताकि बीच शब्द न कटें। हर टुकड़े पर `source`, `page`, `chunk_id`, `start_index` मेटाडेटा जोड़ता है।
6. **[app/embeddings/embedding_service.py](../app/embeddings/embedding_service.py#L19-L55)**
   - **काम**: `SafeOpenAIEmbeddings` (जो LangChain के `Embeddings` इंटरफ़ेस को लागू करता है) और `EmbeddingService` प्रदान करता है। API एरर को पकड़कर सुरक्षित `EmbeddingError` में बदलता है।
7. **[app/vector_store/chroma_store.py](../app/vector_store/chroma_store.py#L39-L136)**
   - **काम**: लोकल ChromaDB (`knowledge_base` कलेक्शन) को मैनेज करता है। `ANONYMIZED_TELEMETRY="False"` सेट करता है, डुप्लीकेट फ़ाइलनाम रोकता है (`DuplicateDocumentError`), और `similarity_search()` से टॉप मैचिंग chunks निकालता है।

#### C. RAG & LLM Layer
8. **[app/rag/retriever.py](../app/rag/retriever.py#L12-L50)**
   - **काम**: `DocumentRetriever` क्लास ChromaStore से टॉप `k` (डिफ़ॉल्ट 4) chunks लाती है और साफ स्टेटस (`ok`, `no_documents`, `no_matches`) लौटाती है। जरूरत पड़ने पर `source_filter` से किसी एक फ़ाइल में भी खोज सकती है।
9. **[app/rag/prompt_templates.py](../app/rag/prompt_templates.py#L12-L63)**
   - **काम**: इसमें दो सख़्त प्रॉम्प्ट टेम्पलेट हैं:
     - `REWRITE_PROMPT`: चैट हिस्ट्री से *"it"*, *"them"* जैसे शब्दों का मतलब निकालकर सवाल को standalone सर्च क्वेरी बनाता है।
     - `ANSWER_PROMPT`: मॉडल को सख़्त आदेश देता है कि सिर्फ़ दिए गए `Document context` से जवाब दे, बाहर की जानकारी न जोड़े, सोर्स और पेज नंबर बताए, और जवाब न मिलने पर तय वाक्य बोले।
10. **[app/rag/rag_chain.py](../app/rag/rag_chain.py#L15-L33)**
    - **काम**: `rewrite_question()` और `generate_answer()` फ़ंक्शन जो प्रॉम्प्ट को डेटा से भरते हैं (`format_messages`) और `llm.invoke()` से जवाब निकालते हैं।
11. **[app/llm/llm_service.py](../app/llm/llm_service.py#L18-L55)**
    - **काम**: `ChatOpenAI` (`temperature=0`, `timeout=60`, `max_retries=1`) का wrapper। इसकी खास बात यह है कि इसमें `client` पैरामीटर दिया गया है जिससे यूनिट टेस्ट्स बिना असली OpenAI API के नकली (Fake) मॉडल इंजेक्ट कर पाते हैं।

#### D. Agentic Graph & Memory Layer
12. **[app/agents/state.py](../app/agents/state.py#L18-L34)**
    - **काम**: `GraphState` TypedDict डिफ़ाइन करता है। इसमें `messages` फ़ील्ड पर `add_messages` reducer लगा है — यानी हर नया मैसेज पुरानी लिस्ट को मिटाने की बजाय उसके पीछे जुड़ता (append होता) जाता है।
13. **[app/agents/workflow.py](../app/agents/workflow.py#L37-L185)**
    - **काम**: पूरे प्रोजेक्ट का "दिमाग़"। 3 नोड्स (`question_analyzer`, `document_retriever`, `answer_generator`) और कंडीशनल राउटर (`route_after_analysis`) को जोड़कर `StateGraph` कम्पाइल करता है और `ask()` फ़ंक्शन देता है।
14. **[app/memory/conversation_memory.py](../app/memory/conversation_memory.py#L27-L44)**
    - **काम**: `MemorySaver()` (in-memory checkpointer) और हर चैट के लिए यूनिक UUID `thread_id` बनाता है ताकि दो अलग-अलग चैट्स की यादें आपस में मिक्स न हों।

#### E. Utilities & Tests
15. **[app/utils/exceptions.py](../app/utils/exceptions.py#L10-L47)** और **[app/utils/helpers.py](../app/utils/helpers.py#L10-L179)**
    - **काम**: कस्टम सेफ़ एरर क्लासेज़ (`AppError`, `DuplicateDocumentError`, आदि), ग्रीटिंग पहचान (`is_greeting`), हिस्ट्री फॉर्मैटिंग (`format_history` - आखिरी 8 पुराने मैसेज तक सीमित), और सोर्स स्निपेट (`180` अक्षर तक ट्रिम) बनाना।
16. **[tests/](../tests/test_workflow.py#L1-L100)** (`test_chunker.py`, `test_document_loader.py`, `test_retriever.py`, `test_workflow.py`, `support.py`)
    - **काम**: बिना एक भी पैसा या इंटरनेट खर्च किए (`HashEmbeddings` और `ScriptedChatModel` की मदद से) पूरे लोडिंग, चंकिंग, क्रोमा सर्च, फॉलो-अप रीराइट और थ्रेड आइसोलेशन को टेस्ट करता है।

---

## 6. तीन तरह की मेमोरी और प्रोजेक्ट के असली फायदे (Infographic)

अक्सर लोग **चैट स्क्रीन**, **LangGraph मेमोरी**, और **ChromaDB** को एक समझ लेते हैं। नीचे दिया गया इन्फोग्राफिक इन तीनों के अंतर और इस प्रोजेक्ट के सबसे बड़े फायदों को दर्शाता है:

![3-Layer Memory Architecture and Key Benefits](images/memory_and_benefits.jpg)

### इस प्रोजेक्ट के 6 बड़े फायदे (Value & Engineering Strengths)

1. **Zero Hallucination Guardrails (सटीक और भरोसेमंद जवाब)**:
   - अगर कोई फ़ाइल नहीं है या कोई मिलता-जुलता chunk नहीं मिलता, तो मॉडल को कॉल ही नहीं किया जाता। जब chunks मिलते हैं, तब भी `temperature=0` और सख़्त `ANSWER_PROMPT` के साथ सोर्स फ़ाइलनाम और पेज नंबर स्क्रीन पर दिखाए जाते हैं।
2. **कंप्यूट और API Cost की भारी बचत**:
   - पूरी 50-100 पेज की PDF हर सवाल पर भेजने के बजाय सिर्फ़ `RETRIEVAL_TOP_K = 4` (सबसे करीब 4 chunks) भेजे जाते हैं।
   - डुप्लीकेट फ़ाइल चेक और ग्रीटिंग बाईपास बेकार की API कॉल्स रोकते हैं।
3. **डॉक्यूमेंट्स के लिए Local Privacy & Persistence**:
   - आपके अपलोड किए गए डॉक्यूमेंट्स और ChromaDB का वेक्टर इंडेक्स किसी क्लाउड डेटाबेस में नहीं, बल्कि आपके ही कंप्यूटर पर `data/chroma_db/` में रहते हैं (हालांकि Embedding व Chat के समय चुने हुए टेक्स्ट OpenAI API पर जाते हैं)। ऐप बंद करके दोबारा चालू करने पर भी फ़ाइलें सुरक्षित रहती हैं।
4. **Smart Context & Thread Isolation**:
   - एक ही चैट में Follow-up सवाल (*"Can I carry them forward?"*) आसानी से समझ आते हैं, लेकिन **New chat** दबाते ही नया `thread_id` बन जाता है और पुरानी चैट नई चैट में दखल नहीं देती।
5. **100% Portable & Clean Architecture**:
   - कोड में कहीं भी हार्डकोडेड लैपटॉप पाथ या API key नहीं है। हर लेयर (`loader`, `chunker`, `embeddings`, `vector_store`, `rag`, `agents`) अलग-अलग मॉड्यूल में है — यानी कल को आप OpenAI की जगह कोई लोकल Ollama मॉडल या Chroma की जगह Pinecone लगाना चाहें, तो सिर्फ़ एक फ़ाइल बदलनी होगी!
6. **Offline Testable**:
   - `pytest -v` चलाने के लिए न इंटरनेट चाहिए न API key — `tests/support.py` के fakes पूरे वर्कफ़्लो को वेरिफ़ाई कर देते हैं।

### दो ज़रूरी सीमाएँ (जो आपको पता होनी चाहिए)
- **RAM-only Chat Memory**: `MemorySaver` चैट की बातचीत को RAM में रखता है। जैसे ही आप Streamlit सर्वर बंद करेंगे या cache क्लियर करेंगे, पुरानी चैट हिस्ट्री मिट जाएगी (हालाँकि अपलोड किए हुए डॉक्यूमेंट्स `data/chroma_db/` में बचे रहेंगे)।
- **Scanned Image PDFs**: `PyPDFLoader` सिर्फ़ टेक्स्ट-लेयर वाली PDFs पढ़ सकता है; अगर कोई PDF सिर्फ़ स्कैन की गई फोटो है (OCR नहीं है), तो ऐप *"no readable text"* एरर दिखाएगा।
