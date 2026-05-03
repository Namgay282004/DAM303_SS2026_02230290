# INTRODUCTION

Data preprocessing is the process of cleaning and formatting raw data before it goes into the model. For Large Language Models, this includes several steps:
*   **Cleaning:** This involves removing “noise” like HTML tags, special characters, emojis, boilerplate text, and URLs.
*   **Filtering:** This means refining a dataset by including or excluding content based on certain quality standards.
*   **Tokenization:** This is the step where text is turned into smaller units called tokens. It is then changed into numerical forms so the model can process it.

LLMs follow the "*Garbage In, Garbage Out*" principle. If a model is trained on poor quality data, it may struggle with hallucinations, faulty reasoning, or biased results. Good preprocessing helps the model learn useful patterns instead of just memorizing data. In the end, it improves efficiency and plays a key role in making the final model smart and reliable.

---

# METHODOLOGY

Started with a sample of 2,000 documents from the C4 English validation split, which is a large web-crawled collection. The baseline statistics give context for all the filtering stages that follow:

**Baseline Statistics:**
*   Number of documents: 2,000
*   Total characters: 4,209,414
*   Average characters per document: 2,105
*   Average words per document: 355
*   Character range: 58 to 57,460 characters
*   Language distribution: 99.7% English, 0.3% other languages (Greek, German, Indonesian, Spanish, Swedish, Estonian)

**Pipeline Stages**

| Stage | Purpose | Parameters | Key Results |
| :--- | :--- | :--- | :--- |
| **1. Language Filter** | Remove non-English documents using *langdetect* (first 500 chars) | Language: English only | **Removed:** 7 docs (0.4%),<br>**Retained:** 1,993 |
| **2. Length Filter** | Remove documents outside word range (navigation menus, corrupted files) | Min: 50 words,<br>Max: 100,000 | **Removed:** 214 docs (10.7%),<br>**Retained:** 1,779 |
| **3. Symbol Filter** | Remove docs with more than 30% non-alphabetic characters (spam, code dumps) | Max ratio: 0.30 | **Removed:** 21 docs (1.2%),<br>**Retained:** 1,758 |
| **4. Text Normalisation** | Fix encoding, remove HTML, normalize whitespace (ftfy, BeautifulSoup, regex, control char removal) | Standard library defaults | **Removed:** 0 docs, All text improved |
| **5. MinHash Deduplication** | Remove near-duplicate documents using MinHash-LSH | k=5, permutations=128, threshold=0.80 | **Removed:** 1 doc (0.1%),<br>**Retained:** 1,757 |

---

# RESULTS

**Baseline Statistics:**
*   Number of documents: 2,000
*   Total characters: 4,209,414
*   Average characters per document: 2,105
*   Average words per document: 355
*   Character range: 58 to 57,460 characters
*   Language distribution: 99.7% English, 0.3% other languages (Greek, German, Indonesian, Spanish, Swedish, Estonian)

**Pipeline Summary Table**

| Stage | Documents | Removed | Retention(%) |
| :--- | :--- | :--- | :--- |
| **Baseline** | 2000 | - | 100% |
| **After Language Filter** | 1993 | 7 | 99.7% |
| **After Length Filter** | 1779 | 214 | 89% |
| **After Symbol Filter** | 1758 | 21 | 87.9% |
| **After Deduplication** | 1757 | 1 | 87.8% |

**Pipeline Visualization**

![Document Count Through Processing Pipeline](pipeline_summary.png)
*Figure 1: Bar chart showing document retention through each pipeline stage. The length filter removed the most documents (10.7%), while deduplication removed very few (0.1%), suggesting low duplication in this dataset.*

---

# OBSERVATIONS

1.  **How much of your dataset was non-English? What types of content did the filter remove? Is it always appropriate to restrict LLM training data to English only?**
    *Only 0.35% of the dataset (7 out of 2,000 documents) was not English. These included one each of Greek, German, Indonesian, Spanish, Swedish, and Estonian text, plus one document with unknown language. For English-only models, removing non-English content is appropriate to maintain linguistic consistency. However, for multilingual models, separate language-specific pipelines are preferred instead of filtering out all non-English text.*

2.  **What types of documents did the minimum and maximum length thresholds remove? Did you find any legitimate content being discarded? How would you adjust the thresholds for a different domain such as social media text?**
    *The length filter removed 214 documents (10.7%). Documents below 50 words are usually navigation menus, footers, or error messages. Documents above 100,000 words are often corrupted files or multiple articles joined together. These thresholds were appropriate for web content, but would need adjustment for other domains such as social media which would require 5–10 word minimum (short posts are normal), while academic papers need 100+ word minimum and 500,000+ word maximum.*

3.  **Show a before-and-after example where ftfy corrected an encoding error. What went wrong in the original text?**
    *In our dataset (C4), the data was already well-cleaned. However, ftfy is critical for raw web crawls, which commonly have broken special characters (e.g., "â€œ" instead of quotation marks) or mixed character encodings. These errors occur when websites use incorrect encoding settings or when crawlers misidentify text encoding. The ftfy library fixes these issues through intelligent pattern matching and typically corrects 1–5% of documents in production pipelines.*

4.  **Compare your results at thresholds 0.70, 0.80, and 0.90. Which threshold would you choose for a real pipeline and why? What is the risk of being too aggressive versus too lenient?**
    *All three thresholds (0.70, 0.80, 0.90) produced similar results (1,757 documents), indicating very few near-duplicates. I would choose threshold 0.80 (balanced) because it removes obvious duplicates while preserving meaningful variations. A too-lenient threshold (0.70) wastes training capacity on redundant patterns, while too-aggressive (0.90) removes similar documents covering different topics, reducing diversity. For academic papers, I would use 0.85–0.90; for news or social media, 0.70–0.75.*

5.  **What fraction of your original data remains after the full pipeline? Do you consider this an acceptable loss? How do production LLM pipelines balance data quality against data quantity?**
    *After the complete pipeline, 87.8% of documents were retained (1,757 out of 2,000). The loss of 12.2% came from:*
    *   *Language filter: 0.35% loss*
    *   *Length filter: 10.35% loss (the biggest stage)*
    *   *Symbol filter: 1.2% loss*
    *   *Deduplication: 0.05% loss*
    *This retention rate is very good. In real production pipelines, retention rates between 50–90% are normal, depending on how clean the original data is. Raw web crawls might keep only 40–60%, while curated sources like Wikipedia keep 85–95%. The key insight is that LLMs need quality over quantity. Training on 1.5 billion clean tokens performs better than training on 2 billion noisy tokens. Production pipelines carefully balance removing bad data against keeping enough data for the model to learn from effectively. Our 87.8% retention represents a healthy balance.*

---

# CONCLUSION

This practical showed that systematic data preprocessing significantly improves the quality of LLM training datasets. The five-stage pipeline, which includes language filtering, length filtering, symbol ratio filtering, text normalization, and deduplication, achieved an 87.8% retention rate while eliminating noisy, low-quality documents. The length filter removed the most documents at 10.7%, while deduplication had a minimal effect at 0.1%. This suggests that the original C4 data was already diverse and well-curated.

**Key learnings:**
*   No single filter is enough to outperform models performance; multiple stages target different types of noise.
*   Retention rates between 80 and 90% are realistic and acceptable in production pipelines.
*   Better input data directly improves model quality and performance.

**What I would do differently with more time:**
*   Use perplexity-based filtering with KenLM to eliminate incoherent text.
*   Train a quality classifier to score documents based on vocabulary diversity and readability.
*   Extend deduplication to the sentence level to remove documents that are nearly identical.
*   Compute pairwise Jaccard similarity distributions to measure dataset diversity.

This practical confirms that data quality engineering is as important as model architecture in building effective LLMs.

---

# APPENDIX

## Task 1: Data Loading & Baseline Statistics

```python
import json
from langdetect import detect, LangDetectException
from collections import Counter

# ---------- Load dataset ----------
def load_jsonl(path):
    docs = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            docs.append(json.loads(line.strip()))
    return docs

docs = load_jsonl('sample_web_text.jsonl')
print(f'Loaded {len(docs)} documents')

# ---------- Compute statistics ----------
def get_stats(docs):
    lengths_chars = [len(d['text']) for d in docs]
    lengths_words = [len(d['text'].split()) for d in docs]
    langs = []
    for d in docs:
        try:
            langs.append(detect(d['text'][:500]))
        except LangDetectException:
            langs.append('unknown')
    return {
        'n_docs': len(docs),
        'total_chars': sum(lengths_chars),
        'avg_chars': sum(lengths_chars) / len(docs),
        'avg_words': sum(lengths_words) / len(docs),
        'min_chars': min(lengths_chars),
        'max_chars': max(lengths_chars),
        'lang_dist': Counter(langs).most_common(10),
    }

baseline = get_stats(docs)
print(baseline)
```

## Task 2: Heuristic Filtering & Text Normalisation

### Step 2a: Language Filter

```python
from langdetect import detect, LangDetectException

def filter_english(docs):
    """
    Return only documents whose language is detected as English.
    Discard documents with undetermined language.
    """
    english_docs = []
    for doc in docs:
        try:
            lang = detect(doc['text'][:500])
            if lang == 'en':
                english_docs.append(doc)
        except LangDetectException:
            # Discard documents with undetermined language
            pass
    return english_docs

# Store count before filtering
count_before_lang = len(docs)
docs = filter_english(docs)
count_after_lang = len(docs)

print(f'Before language filter : {count_before_lang} docs')
print(f'After language filter  : {count_after_lang} docs')
print(f'Removed                : {count_before_lang - count_after_lang} docs ({(count_before_lang - count_after_lang)/count_before_lang*100:.1f}%)')
```

### Step 2a: Language Filter (Length Filter)
*(Note: Titled identically in the original document, but functionally the Length Filter)*

```python
def filter_length(docs, min_words=50, max_words=100_000):
    """
    Return only documents whose word count is between min_words and max_words.
    Word count = number of whitespace-separated tokens in the text.
    """
    filtered_docs = []
    for doc in docs:
        word_count = len(doc['text'].split())
        if min_words <= word_count <= max_words:
            filtered_docs.append(doc)
    return filtered_docs

# Store count before filtering
count_before_len = len(docs)
docs = filter_length(docs)
count_after_len = len(docs)

print(f'Before length filter : {count_before_len} docs')
print(f'After length filter  : {count_after_len} docs')
print(f'Removed              : {count_before_len - count_after_len} docs ({(count_before_len - count_after_len)/count_before_len*100:.1f}%)')
```

### Step 2c: Symbol Ratio Filter

```python
def filter_symbol_ratio(docs, max_ratio=0.30):
    """
    Return only documents where the non-alphabetic character ratio is <= max_ratio.
    ratio = (len(text) - alphabetic_count) / len(text)
    """
    filtered_docs = []
    for doc in docs:
        text = doc['text']
        if len(text) == 0:
            continue
        alphabetic_count = sum(c.isalpha() for c in text)
        symbol_ratio = (len(text) - alphabetic_count) / len(text)
        if symbol_ratio <= max_ratio:
            filtered_docs.append(doc)
    return filtered_docs

# Store count before filtering
count_before_sym = len(docs)
docs = filter_symbol_ratio(docs)
count_after_sym = len(docs)

print(f'Before symbol filter : {count_before_sym} docs')
print(f'After symbol filter  : {count_after_sym} docs')
print(f'Removed              : {count_before_sym - count_after_sym} docs ({(count_before_sym - count_after_sym)/count_before_sym*100:.1f}%)')
```

### Step 2d: Text Normalisation

```python
import re
import ftfy
from bs4 import BeautifulSoup

def normalise_text(text):
    # Fix encoding errors such as mojibake and incorrect quote characters
    text = ftfy.fix_text(text)
    
    # Remove any residual HTML tags
    text = BeautifulSoup(text, 'html.parser').get_text(separator=' ')
    
    # Collapse multiple whitespace characters into a single space
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove null bytes and ASCII control characters
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
    
    return text

# Store a sample before normalisation for observation
sample_before = docs[0]['text'][:300] if len(docs) > 0 else ""

# Apply normalisation
for d in docs:
    d['text'] = normalise_text(d['text'])

sample_after = docs[0]['text'][:300] if len(docs) > 0 else ""
print('Normalisation complete')
print(f'\nTotal documents after Task 2: {len(docs)}')
```

## Task 3: Near-Deduplication with MinHash

### Step 3a: Shingling Function

```python
def get_shingles(text, k=5):
    """
    Return the set of all overlapping character k-grams in text.
    Lowercase text before shingling.
    Example: get_shingles('Hello', k=3) -> {'hel', 'ell', 'llo'}
    """
    text = text.lower()
    shingles = set()
    for i in range(len(text) - k + 1):
        shingles.add(text[i:i+k])
    return shingles

# Test the function
test_shingles = get_shingles('Hello', k=3)
print(f"Test: get_shingles('Hello', k=3) = {test_shingles}")
print(f"Expected: {{'hel', 'ell', 'llo'}}")
print(f"Match: {test_shingles == {'hel', 'ell', 'llo'}}")
```

### Step 3b: MinHash Deduplication Pipeline

```python
from datasketch import MinHash, MinHashLSH
import copy

def minhash_dedup(docs, threshold=0.80, num_perm=128):
    """
    Remove near-duplicate documents using MinHash LSH.
    threshold : Jaccard similarity above which two docs are considered duplicates.
    num_perm  : Number of hash functions. Higher value = more accurate estimate.
    """
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    minhashes = {}
    
    # Build a MinHash signature for every document
    for i, d in enumerate(docs):
        m = MinHash(num_perm=num_perm)
        for shingle in get_shingles(d['text']):
            m.update(shingle.encode('utf-8'))
        minhashes[i] = m
        
    # Insert into LSH index, skipping documents similar to ones already inserted
    unique_ids = set()
    for i, m in minhashes.items():
        result = lsh.query(m)
        if not result:
            lsh.insert(str(i), m)
            unique_ids.add(i)
            
    return [docs[i] for i in sorted(unique_ids)]

# Save a backup before deduplication for the threshold experiment below
docs_backup = copy.deepcopy(docs)

print(f'Before deduplication : {len(docs)} docs')
docs = minhash_dedup(docs, threshold=0.80)
count_after_dedup = len(docs)

print(f'After deduplication  : {count_after_dedup} docs')
print(f'Removed              : {len(docs_backup) - count_after_dedup} docs ({(len(docs_backup) - count_after_dedup)/len(docs_backup)*100:.1f}%)')
```

### Step 3c: Threshold Experiment

```python
# Run minhash_dedup at three different thresholds
thresholds = [0.70, 0.80, 0.90]
threshold_results = {}

print("=== THRESHOLD EXPERIMENT ===")
for threshold in thresholds:
    docs_temp = copy.deepcopy(docs_backup)
    docs_temp = minhash_dedup(docs_temp, threshold=threshold)
    threshold_results[threshold] = len(docs_temp)
    print(f"Threshold {threshold}: {len(docs_temp)} docs remain")

print("\nObservations:")
print(f" - Lower threshold (0.70) is more lenient: {threshold_results[0.70]} docs")
print(f" - Medium threshold (0.80) is balanced: {threshold_results[0.80]} docs")
print(f" - Higher threshold (0.90) is more aggressive: {threshold_results[0.90]} docs")
```

## Task 4: Final Statistics & Pipeline Summary

```python
final = get_stats(docs)

print('\n=== PIPELINE SUMMARY ===')
print(f'Baseline             : {baseline["n_docs"]} docs')
print(f'After language filter: {count_after_lang} docs')
print(f'After length filter  : {len(filtered_length_docs)} docs') # filtered_length_docs from previous step logic
print(f'After symbol filter  : {len(pre_normalized_docs)} docs') # pre_normalized_docs from previous step logic
print(f'After deduplication  : {final["n_docs"]} docs')
print(f'Retention rate       : {final["n_docs"] / baseline["n_docs"] * 100:.1f}%')
print(f'\nAvg length (chars)   : {baseline["avg_chars"]:.0f} -> {final["avg_chars"]:.0f}')
print(f'Avg length (words)   : {baseline["avg_words"]:.0f} -> {final["avg_words"]:.0f}')
```

### Pipeline Visualization

```python
import matplotlib.pyplot as plt

# Prepare data for visualization
stages = [
    'Baseline',
    'Language\nFilter',
    'Length\nFilter',
    'Symbol\nFilter',
    'Deduplication'
]

doc_counts = [
    baseline['n_docs'],
    count_after_lang,
    len(filtered_length_docs),
    len(pre_normalized_docs),
    final['n_docs']
]

# Create bar chart
fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#ecf00f', '#dc1df5', '#17b4db', '#14d11e', '#e76a16']
bars = ax.bar(stages, doc_counts, color=colors, alpha=0.7, edgecolor='black')

# Add value labels on bars
for bar, count in zip(bars, doc_counts):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(count)}',
            ha='center', va='bottom', fontweight='bold')

ax.set_ylabel('Number of Documents', fontsize=12, fontweight='bold')
ax.set_xlabel('Pipeline Stage', fontsize=12, fontweight='bold')
ax.set_title('Document Count Through Processing Pipeline', fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim(0, baseline['n_docs'] * 1.1)

plt.tight_layout()
plt.savefig('pipeline_summary.png', dpi=300, bbox_inches='tight')
plt.show()

print("Chart saved as 'pipeline_summary.png'")
```