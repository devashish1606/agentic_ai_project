# Embedding + Local Storage (`embedding_service.py` -> `chroma_store.py`) — Visual Example

पिछले स्टेप में `chunker.py` ने आपके `Resume.pdf` को **3 Chunks** (`Chunk 0`, `Chunk 1`, `Chunk 2`) में बाँटा। अब देखिए [embedding_service.py](../app/embeddings/embedding_service.py#L19-L55) और [chroma_store.py](../app/vector_store/chroma_store.py#L84-L130) उन 3 टुकड़ों को कैसे **Numbers (Vectors)** में बदलकर आपके लैपटॉप पर सेव करते हैं:

![How embedding_service.py and chroma_store.py Work](images/embedding_and_chroma_visual.png)

---

## 1. अंदर क्या होता है? (4 छोटे स्टेप्स)

```mermaid
flowchart LR
    A["3 Resume Chunks"] --> B{"has_source('Resume.pdf')\nपहले से DB में है?"}
    B -- "हाँ" --> C["DuplicateDocumentError\n(API कॉल और पैसे बच गए!)"]
    B -- "नहीं" --> D["API Hit #1: text-embedding-3-small\nहर chunk -> float vector"]
    D --> E["data/chroma_db/ में सेव\n(ID + Text + Vector + Metadata)"]
    D -. "अगर बीच में Error आए" .-> F["delete_source('Resume.pdf')\nपूरा अपलोड Rollback!"]
```

---

## 2. Example: आपका Resume Vector और Database Row में कैसा दिखता है?

जब `store.add_chunks(chunks)` चलता है, तो OpenAI **API Hit #1** में हर chunk का **Meaning Vector** (दशमलव संख्याओं की एक लंबी लिस्ट) लौटता है। फिर ChromaDB आपके लोकल फ़ोल्डर `data/chroma_db/` में हर chunk को ऐसे सेव करता है:

| `id` | `document` (असली टेक्स्ट) | `embedding` (OpenAI Vector) | `metadata` |
| :--- | :--- | :--- | :--- |
| `Resume.pdf::chunk::0` | `"AARAV VERMA — TechNova... Reduced API token cost by 60%"` | `[0.021, -0.048, 0.114, ..., 0.009]` | `source: "Resume.pdf"`, `page: 1`, `start_index: 0` |
| `Resume.pdf::chunk::1` | `"DataFlow Labs... Personal Knowledge Assistant"` | `[-0.015, 0.072, 0.039, ..., -0.024]` | `source: "Resume.pdf"`, `page: 1`, `start_index: 780` |
| `Resume.pdf::chunk::2` | `"EDUCATION: B.Tech CS... AWS Certified"` | `[-0.064, 0.011, -0.088, ..., 0.053]` | `source: "Resume.pdf"`, `page: 1`, `start_index: 1560` |

> ध्यान दें: ChromaDB **सिर्फ़ नंबर नहीं रखता** — यह असली टेक्स्ट (`document`) और `metadata` को भी उसी वेक्टर के बगल में सेव करता है, ताकि बाद में सर्च के समय LLM को पढ़ने के लिए पूरा पैराग्राफ़ और UI को दिखाने के लिए फ़ाइल/पेज नंबर तुरंत मिल जाए!

---

## 3. तीन मुख्य बातें जो इसे स्मार्ट बनाती हैं

1. **Cosine Similarity (`"hnsw:space": "cosine"`) — शब्द नहीं, मतलब मैच होता है**:
   - मान लीजिए बाद में आप पूछते हैं: *"How did Aarav cut LLM expenses?"*
   - Resume में `"expenses"` शब्द नहीं लिखा, वहाँ `"Reduced API token cost"` लिखा है — लेकिन OpenAI दोनों का Vector **एक ही दिशा** में बनाता है। दोनों के बीच का Angle (कोण) सबसे छोटा होने की वजह से ChromaDB तुरंत `Chunk 0` उठा लाता है!
2. **Duplicate Guard (`has_source`)**:
   - अगर आप गलती से `Resume.pdf` दोबारा अपलोड करें, तो [chroma_store.py](../app/vector_store/chroma_store.py#L89-L93) OpenAI API कॉल करने से पहले ही रोक देता है ताकि दोबारा पैसे न कटें।
3. **Atomic Rollback (`delete_source`)**:
   - अगर Embedding API या डिस्क पर लिखते समय इंटरनेट कट जाए या कोई एरर आ जाए, तो [chroma_store.py](../app/vector_store/chroma_store.py#L97-L102) तुरंत `delete_source("Resume.pdf")` चलाकर अधूरा डेटा साफ कर देता है।
