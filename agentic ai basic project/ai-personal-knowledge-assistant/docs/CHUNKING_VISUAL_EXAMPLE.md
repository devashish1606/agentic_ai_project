# Chunking (`chunker.py`) — एक Resume का Visual Example

मान लीजिए आपने एक **Resume (`Resume.pdf`)** अपलोड किया है जिसके Page 1 पर कुल **2,100 अक्षर (characters)** हैं। नीचे दी गई इमेज में देखिए कि [chunker.py](../app/document_processing/chunker.py#L18-L60) इसे कैसे काटता है:

![How chunker.py Splits a Resume](images/chunking_resume_visual.png)

---

## 1. `chunker.py` कट कैसे लगाता है? (सीधा नियम)

आपके प्रोजेक्ट में डिफ़ॉल्ट सेटिंग है: `CHUNK_SIZE = 1000` और `CHUNK_OVERLAP = 200` ([settings.py](../app/config/settings.py#L65-L66))।

`RecursiveCharacterTextSplitter` कभी भी सीधे 1000वें अक्षर पर शब्द के बीच से कैंची नहीं चलाता। वह इस क्रम में साफ़ जगह ढूँढता है:

```mermaid 
flowchart LR
    A["1000 chars की लिमिट पास आई"] --> B{"क्या पास में खाली लाइन\n(\\n\\n) है?"}
    B -- "हाँ" --> C["वहीं से काटो (Best!)"]
    B -- "नहीं" --> D{"क्या लाइन ब्रेक\n(\\n) है?"}
    D -- "हाँ" --> E["वहीं से काटो"]
    D -- "नहीं" --> F{"क्या Space (' ') है?"}
    F -- "हाँ" --> G["शब्द के बीच से मत काटो, Space से काटो"]
```

---

## 2. Example: एक काल्पनिक Resume कटने के बाद कैसा दिखता है?

मान लीजिए `loader.py` ने `Resume.pdf` (Page 1) से यह पूरा टेक्स्ट निकाला:
- `0 – 380` : नाम, Summary
- `380 – 980` : Skills और Company #1 (`TechNova`) का Experience
- `980 – 1560` : Company #2 (`DataFlow Labs`) और Projects
- `1560 – 2100` : Education और Certifications

जब यह टेक्स्ट `chunk_documents()` से बाहर आता है, तो यह **3 अलग-अलग Chunk Objects** बन चुका होता है:

### Chunk 0 (`0 -> 980`)
```text
page_content:
"AARAV VERMA — Senior Python & AI Engineer
Summary: 5+ years building RAG & FastAPI...

SKILLS: Python, LangChain, LangGraph, SQL...
EXPERIENCE: TechNova (2023-2026)
- Built enterprise document Q&A pipeline
- Reduced API token cost by 60% using Top-K chunk retrieval and caching..."

metadata:
{
  "source": "Resume.pdf",
  "chunk_id": "Resume.pdf::chunk::0",
  "page": 1,
  "start_index": 0
}
```

### Chunk 1 (`780 -> 1760`) — *200 अक्षर पीछे से दोबारा शुरू!*
```text
page_content:
"- Reduced API token cost by 60% using Top-K chunk retrieval and caching...   <-- [OVERLAP]

EXPERIENCE: DataFlow Labs (2021-2023)
- Designed ETL pipelines & vector search
PROJECTS: Personal Knowledge Assistant
- Implemented 3-node LangGraph agent..."

metadata:
{
  "source": "Resume.pdf",
  "chunk_id": "Resume.pdf::chunk::1",
  "page": 1,
  "start_index": 780
}
```

### Chunk 2 (`1560 -> 2100`) — *आखिरी हिस्सा*
```text
page_content:
"PROJECTS: Personal Knowledge Assistant
- Implemented 3-node LangGraph agent...   <-- [OVERLAP]

EDUCATION:
B.Tech in Computer Science (2017-2021)
CERTIFICATIONS:
AWS Certified Developer, DeepLearning.AI"

metadata:
{
  "source": "Resume.pdf",
  "chunk_id": "Resume.pdf::chunk::2",
  "page": 1,
  "start_index": 1560
}
```

---

## 3. इससे फायदा क्या हुआ? (बस 3 लाइन में)

1. **जवाब बीच में नहीं कटेगा**: अगर कोई पूछ ले *"TechNova में token cost कैसे कम की?"* या *"Personal Knowledge Assistant प्रोजेक्ट में क्या किया?"*, तो overlap की वजह से पूरी लाइन एक ही chunk में सुरक्षित मिल जाती है।
2. **सोर्स एकदम सटीक दिखता है**: हर chunk के `metadata` में `source`, `page` और `chunk_id` जुड़ा रहता है, इसलिए UI में जवाब के नीचे `Resume.pdf (page 1)` दिखता है।
3. **अगर Resume में 2 पेज हों?**: `PyPDFLoader` Page 1 और Page 2 को अलग रखता है, इसलिए Page 1 के chunks पर `page: 1` और Page 2 के chunks पर `page: 2` जुड़ता है (chunks दो अलग पेजों को आपस में मिक्स नहीं करते)।
