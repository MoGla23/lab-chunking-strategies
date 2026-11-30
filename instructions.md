# Slice docs the way Google wishes you would

> **How you'll submit this lab**
>
> This repo is your lab. Fork it, do the work described below in your fork, then open a pull
> request back into this repository. An AI reviewer will check your PR against `rubric.md` and
> leave feedback directly on the PR. See `README.md` for the full workflow.

**Scenario**  
You're working on a RAG system for a client who wants to query information from both a podcast transcript about Trustworthy AI and a PDF document on the same topic. Different content types require different chunking strategies, and you need to explore multiple approaches to find the optimal solution.

**Learning Objectives**
- [ ] Implement multiple chunking strategies (fixed-size, semantic, recursive character)
- [ ] Compare chunking approaches for audio transcripts vs PDF documents
- [ ] Understand how chunk size and overlap affect retrieval quality
- [ ] Evaluate chunking results visually and quantitatively
- [ ] Make informed recommendations about chunking strategies for different content types

**Estimated Time:** 90-120 minutes

**Prerequisites:**
- [ ] Basic understanding of RAG concepts
- [ ] Familiarity with Python and Jupyter notebooks
- [ ] Knowledge of text processing libraries

---

## Core path

1. Complete **Step 1: Setup and Data Loading**.
2. Complete **Step 2: Implement Fixed-Size Chunking**.
3. Complete **Step 3: Implement Recursive Character Chunking**.
4. Complete **Step 4: Implement Token-Based Chunking**.
5. Complete **Step 6: Visualize and Compare Results**.
6. Complete **Step 7: Analyze Chunk Quality**.
7. Complete **Step 8: Make Recommendations**.

> **Work requirement:** The tips provide guidance and partial templates. They do not provide the complete solution. You must do the work, run the checks, and explain your own result.

## Introduction

Chunking is a critical step in building effective RAG systems. The way you split documents directly impacts retrieval quality, context preservation, and overall system performance. This lab explores different chunking strategies using real-world content: a Trustworthy AI podcast transcript and a Trustworthy AI PDF document.

**Why this matters:**
- Podcast transcripts have natural conversation flow and pauses
- PDFs have structured sections, headers, and formatting
- Different chunking strategies preserve different types of context
- Choosing the wrong strategy can break semantic meaning

**Success criteria:**
- [ ] Successfully chunk both podcast and PDF using at least **2 different strategies**
- [ ] Visualize and compare chunk characteristics (size, overlap, boundaries)
- [ ] Document trade-offs between strategies
- [ ] Make a recommendation for each content type

---

## Reference Materials

**Content Sources:**
- Trustworthy AI Podcast (to be provided by the TA)
- Trustworthy AI PDF (to be provided by the TA)

**Documentation:**
- [LangChain Text Splitters](https://docs.langchain.com/oss/python/integrations/splitters/index#text-splitters)
- [ChunkViz - Visualize chunking strategies](https://chunkviz.up.railway.app/#explanation)
- [RecursiveCharacterTextSplitter Documentation](https://python.langchain.com/docs/modules/data_connection/document_transformers/text_splitters/recursive_text_splitter)

---

## Step-by-Step Instructions

### Step 1: Setup and Data Loading

**Objective:** Set up your environment and load both content sources.

**What to do:**
1. Create a new Jupyter notebook: `chunking_strategies.ipynb`
2. Install required packages:
   ```python
   !pip install langchain langchain-community pypdf2 python-dotenv openai tiktoken
   ```
3. Load environment variables for API keys if needed
4. Load the podcast audio file
5. Transcribe the audio file (save it to a local file)
6. Load the PDF document (from URL or local file)

**Expected first output:** package installation completes with no errors and your notebook can import the required text splitter classes.

---

### Step 2: Implement Fixed-Size Chunking

**Objective:** Create fixed-size chunks for both documents.

**What to do:**
1. Use `CharacterTextSplitter` with fixed chunk size
2. Experiment with different sizes: 500, 1000, 2000 characters
3. Try different overlap values: 0, 50, 100 characters
4. Compare results between podcast and PDF

**Analysis questions:**
- Does fixed-size chunking break sentences in the middle?
- How does it handle paragraph boundaries?
- Which content type handles fixed-size chunking better?

---

### Step 3: Implement Recursive Character Chunking

**Objective:** Use recursive character splitting, which tries to preserve semantic boundaries.

**What to do:**
1. Use `RecursiveCharacterTextSplitter` (recommended by LangChain)
2. Experiment with chunk sizes: 500, 1000, 2000 tokens
3. Try different separators priority
4. Compare with fixed-size results

**Code template:**
<details>
<summary>Show code for this step (python)</summary>

```python
# Recursive character chunking (tries to split on paragraphs, then sentences, then words)
recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""]
)

pdf_chunks_recursive = recursive_splitter.split_text(pdf_text)
podcast_chunks_recursive = recursive_splitter.split_text(podcast_text)

```

</details>

**Analysis questions:**
- Does recursive chunking preserve sentence boundaries better?
- How does it handle the podcast's conversational structure?
- Does it respect PDF section headers?

---

### Step 4: Implement Token-Based Chunking

**Objective:** Chunk based on token count (more accurate for LLM context windows).

**What to do:**
1. Use `TokenTextSplitter` or calculate tokens manually
2. Chunk to specific token counts (e.g., 500, 1000 tokens)
3. Compare token-based vs character-based chunking

**Code template:**
<details>
<summary>Show code for this step (python)</summary>

```python
# Token-based chunking
token_splitter = TokenTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

pdf_chunks_tokens = token_splitter.split_text(pdf_text)
podcast_chunks_tokens = token_splitter.split_text(podcast_text)

print(f"PDF: {len(pdf_chunks_tokens)} chunks")
print(f"Podcast: {len(podcast_chunks_tokens)} chunks")

# Compare actual token counts - IMPORTANT!
import tiktoken
encoding = tiktoken.get_encoding("cl100k_base")

for i, chunk in enumerate(pdf_chunks_tokens[:3]):
    token_count = len(encoding.encode(chunk))
    print(f"Chunk {i+1}: {token_count} tokens, {len(chunk)} characters")
```

</details>

---

### Step 5: Semantic Chunking (Optional - Advanced)

Note: this should be run on Colab for maximum compatibility.

**Objective:** Explore semantic chunking that splits based on meaning rather than size.

**What to do:**
1. Use sentence transformers to find semantic boundaries
2. Split when semantic similarity drops significantly
3. Compare with size-based approaches

**Code template:**
<details>
<summary>Show code for this step (python)</summary>

```python
# Semantic chunking (optional advanced approach)
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

def semantic_chunk(text, threshold=0.7):
    """Split text based on semantic similarity between sentences"""
    sentences = text.split('. ')
    if len(sentences) < 2:
        return [text]
    
    embeddings = model.encode(sentences)
    chunks = []
    current_chunk = [sentences[0]]
    
    for i in range(1, len(sentences)):
        similarity = np.dot(embeddings[i-1], embeddings[i])
        if similarity < threshold:
            chunks.append('. '.join(current_chunk))
            current_chunk = [sentences[i]]
        else:
            current_chunk.append(sentences[i])
    
    if current_chunk:
        chunks.append('. '.join(current_chunk))
    
    return chunks

# TIP: Apply to a sample (semantic chunking can be slow on large texts)
pdf_sample = pdf_text[:5000]  # First 5000 chars
pdf_chunks_semantic = semantic_chunk(pdf_sample)
print(f"Semantic chunks from sample: {len(pdf_chunks_semantic)}")
```

</details>

---

### Step 6: Visualize and Compare Results

**Objective:** Create visualizations to compare chunking strategies.

**What to do:**
1. Create a comparison table of chunk statistics
2. Visualize chunk size distributions
3. Identify where chunks break (sentence boundaries, paragraphs, etc.)
4. Document trade-offs

---

### Step 7: Analyze Chunk Quality

**Objective:** Evaluate chunk quality by checking boundary preservation.

**What to do:**
1. Check how often chunks break in the middle of sentences
2. Check how often chunks break in the middle of paragraphs
3. Identify which strategy preserves context best

---

### Step 8: Make Recommendations

**Objective:** Document your findings and make recommendations.

**What to do:**
1. Create a summary table comparing strategies
2. Write recommendations for each content type
3. Explain trade-offs and when to use each approach

**Deliverable template:**
<details>
<summary>Show code for this step (markdown)</summary>

```markdown
## Chunking Strategy Recommendations

### For PDF Documents:
**Recommended Strategy:** [Your choice]
**Reasoning:**
- [Why this works best for PDFs]
- [Key advantages]
- [Optimal chunk size and overlap]

### For Podcast Transcripts:
**Recommended Strategy:** [Your choice]
**Reasoning:**
- [Why this works best for transcripts]
- [Key advantages]
- [Optimal chunk size and overlap]

### Trade-offs Summary:
| Strategy | Pros | Cons | Best For |
|----------|------|------|----------|
| Fixed-Size | Simple, predictable | Breaks context | Uniform content |
| Recursive | Preserves structure | More complex | Structured docs |
| Token-Based | Accurate for LLMs | Requires tokenizer | LLM integration |
| Semantic | Meaning-based | Computationally expensive | Complex content |
```

</details>

---

## Submission Guidelines

Submit one `lab_proof.md` with the code or workflow export, one run or query with its input, the evidence it produced, the final output, and one failure or limitation you hit.

- Make `lab_proof.md` the entry point for the reviewer.
- Keep supporting files next to it and link them from `lab_proof.md`.

## Extension Activities (Optional)

1. **Test with actual RAG retrieval:** Embed chunks and test retrieval quality
2. **Experiment with overlap:** Find optimal overlap percentage for each strategy
3. **Hybrid approach:** Combine multiple strategies (e.g., semantic boundaries with size limits)
4. **Metadata preservation:** Ensure chunk metadata (source, page number, timestamp) is maintained

---

## Resources

- [LangChain Text Splitters Documentation](https://docs.langchain.com/oss/python/integrations/splitters/index#text-splitters)
- [ChunkViz Tool](https://chunkviz.up.railway.app/) - Visualize how different strategies split your text
- [OpenAI Tokenizer](https://platform.openai.com/tokenizer) - Understand token counting
- [Sentence Transformers](https://www.sbert.net/) - For semantic chunking

---

## Troubleshooting

**Issue:** Chunks are too small or too large
- **Solution:** Adjust `chunk_size` parameter. Start with 1000 characters and adjust based on your content.

**Issue:** Important context is being split across chunks
- **Solution:** Increase `chunk_overlap` to preserve context at boundaries.

**Issue:** Recursive chunking isn't respecting structure
- **Solution:** Adjust the `separators` list to prioritize your content's structure (e.g., `["\n\n\n", "\n\n", "\n", ". "]` for PDFs with clear section breaks).

**Issue:** Token-based chunking gives different results than expected
- **Solution:** Verify your tokenizer matches the model you'll use (e.g., use `tiktoken` with `cl100k_base` for GPT-4).

## Progressive tips and templates

Use this section after you try the core path.

### Tip 1: Complete one checkpoint

Finish one task and record its evidence before you start the next task.

### Tip 2: Open only the help for the current task

If the lab contains a collapsed code block, open the block for the current step. The block is a partial template. It is not the complete solution.

### Tip 3: Ask for one missing piece

If you are stuck, state the task, the result you expected, the result you observed, and the smallest check you tried.

## Learning flow and CFU

Use this workflow for the lab.

1. Complete the core path before you start optional work.
2. Work on one step at a time. Use a 20-minute work block.
3. After each block, write one sentence: what changed, what you observed, or what you will check next.
4. If you are stuck for 10 minutes, stop. Record the symptom, two possible causes, and the smallest next check.
5. Use AI for explanation, review, or debugging. Keep the final code, evidence, and decisions in your own files.

### CFU check

Submit `lab_proof.md` with these five items:

- The lab goal and the artifact that you changed.
- One input or run and the evidence that it produced.
- The final output.
- One failure, limitation, or unanswered question.
- One reusable rule for your next lab.

Use short sentences. Name files, commands, inputs, and outputs. This check supports clear technical writing, focused task steps, and structured reflection.
