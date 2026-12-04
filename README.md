# Grounded RAG

A citation-grounded question-answering system over research papers, with an evaluation harness that scores retrieval, citations, answer correctness, and abstention. The generator and the judge are [Grok 4.7](https://docs.x.ai/developers/grok-4-7) (`grok-4.7`) on the xAI Responses API.

The point of the project is the measurement loop: a frozen test set, a small set of baselines, and a written result for each change to chunking, retrieval, or the prompt.

Resume line to aim at: built a citation-grounded RAG system over research papers and an eval harness for retrieval recall, citation precision, and abstention, and compared dense, lexical, and hybrid search against a closed-book baseline on a frozen test set.

## Flow

Use this when you walk someone through the project. Say it top to bottom: labeled data, indexes, four systems, then the scorecard. The closed-book arm never sees chunks, so it shows how much of the score is just the model remembering the paper.

The same chart is drawn in the browser at [docs/flow.html](docs/flow.html). Mermaid is installed in this folder (`mermaid` and `@mermaid-js/mermaid-cli`). Rebuild the picture with `npm run diagram` after editing `docs/flow.mmd`.

```mermaid
flowchart TD
  papers["Qasper validation papers"] --> questions["Questions, gold answers, evidence quotes"]
  questions --> split["Dev and test, split by paper"]
  split --> chunks["Chunks, about 400 tokens"]
  chunks --> gold["Gold chunk ids from evidence overlap"]

  subgraph indexes [Indexes]
    direction LR
    bm25["BM25 index, local"]
    dense["Dense index, xAI embeddings API"]
  end
  gold --> bm25
  gold --> dense

  subgraph systems [Four systems]
    direction LR
    closed["Closed book: grok-4.7, no chunks"]
    lex["BM25, top 5"]
    vec["Dense, top 5"]
    hybrid["Hybrid, reciprocal rank fusion"]
  end
  bm25 --> lex
  dense --> vec
  bm25 --> hybrid
  dense --> hybrid

  subgraph answerpath [Answer and judge]
    direction LR
    answer["grok-4.7: answer, citations, abstain"]
    human["30 hand-labeled dev examples"]
    judge["Judge: grok-4.7, cited chunks only"]
  end
  lex --> answer
  vec --> answer
  hybrid --> answer
  human --> judge
  answer --> judge

  metrics["Hit rate, citation precision, abstention, correctness, faithfulness, cost"]
  closed --> metrics
  answer --> metrics
  judge --> metrics
```

What each comparison is for:

| System | What you say in the interview |
| --- | --- |
| Closed book | Grok 4.7 answers with no document. This is the memory baseline. |
| BM25 | Lexical search. Strong when the question repeats the paper’s wording. |
| Dense | Embedding search. There to catch paraphrases BM25 misses. |
| Hybrid | BM25 and dense fused. This is the system you would ship if it wins on dev. |

The scorecard is the same for every row: retrieval hit rate, citation precision, abstention, correctness, faithfulness, and dollar cost. The judge is a second Grok 4.7 call. Before you trust it, you hand-label 30 dev examples and report how often you and the judge agree.

## Models

Nothing in this project is a local copy of Grok. `grok-4.7` is served by xAI. You need an API key from [console.x.ai](https://console.x.ai). Put it in `.env` as `XAI_API_KEY`. The same key covers generation and embeddings.

| Component | Where it runs | Needs a key |
| --- | --- | --- |
| `grok-4.7` answers | xAI Responses API, `https://api.x.ai/v1` | Yes |
| `grok-4.7` judge | Same API, separate call, reasoning effort `low` | Yes |
| Embeddings | xAI `POST /v1/embeddings`. Confirm the live id with `GET /v1/embedding-models` before indexing. Examples use `v1`. | Yes |
| BM25 | Local, `bm25s` over your chunks | No |
| Qasper papers | Downloaded once from Hugging Face into `data/raw/` | No |

Do not look for Grok weights to download. There is no local checkpoint for this plan. BM25 and the saved dataset run with no key. The first call that needs the key is embedding the chunks, then answering.

## Setup

Environment name: `grounded-rag`. Python 3.11. Libraries are listed in `requirements.txt`.

```bash
conda activate grounded-rag
cp .env.example .env
# paste your key into .env, then:
# python -c "from dotenv import load_dotenv; ..." once the client exists
```

Create it again on another machine with:

```bash
conda create -n grounded-rag python=3.11 -y
conda activate grounded-rag
pip install -r requirements.txt
```

The Hugging Face repo `allenai/qasper` is still a dataset script. `datasets` 5.x will not run those scripts, so the files come from the official release instead (CC BY 4.0):

- Train and dev archive: `https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz`
- Dev file used by this project: `data/raw/qasper-dev-v0.3.json`
- Train file, unused in v1: `data/raw/qasper-train-v0.3.json`

Both live under `data/raw/` and are gitignored. Rebuild with:

```bash
mkdir -p data/raw
curl -L --fail -o data/raw/qasper-train-dev-v0.3.tgz \
  https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz
tar -xzf data/raw/qasper-train-dev-v0.3.tgz -C data/raw
```

## What “done” means

- A local index over a fixed set of papers, rebuilt by one command from the public dataset.
- A frozen dev set and a frozen test set, split by paper so no paper appears in both.
- Four systems on the same questions: closed-book Grok, BM25, dense retrieval, and hybrid retrieval.
- Per-question logs: retrieved chunks, the model’s answer, the chunk ids it cited, and whether it abstained.
- A short results write-up with the metrics below, plus a 30-example human check of the judge.

Out of scope for v1: a chat UI, user accounts, agent tool-use, fine-tuning the embedding model, and any live web search. Grok’s built-in web search and X search stay off, so every answer has to come from the index or from an explicit abstention.

## Stack

| Piece | Choice | Why |
| --- | --- | --- |
| Language | Python 3.11+ | Dataset tooling and eval scripts stay in one language. |
| Corpus | [`allenai/qasper`](https://huggingface.co/datasets/allenai/qasper) validation split | Questions include extractive spans, yes/no labels, free-form answers, unanswerable flags, and evidence quotes. |
| Generator | `grok-4.7` via `POST https://api.x.ai/v1/responses` | The model you want on the project. 500k context, text in, text out. Knowledge cutoff is May 2026. |
| Embeddings | xAI `POST /v1/embeddings` | Same key as generation. Confirm the live model id with `GET /v1/embedding-models` before locking a run; published examples use `v1`. Prefix passage text with `passage: ` and queries with `query: `. |
| Lexical search | `bm25s` | Fast local baseline. No server. |
| Vector store | LanceDB, local files under `data/index/` | Enough for a few thousand chunks. No hosted database to talk about in an interview unless you operated one. |
| Client | Official `openai` Python SDK pointed at `https://api.x.ai/v1` | Responses API is the supported interface. Chat Completions is legacy. |
| Config | One YAML file per experiment | The results table must name the config that produced it. |

Pricing to budget against, from the [model page](https://docs.x.ai/developers/models), for prompts under 200k tokens: Grok 4.7 is $2 / $0.50 / $6 per 1M input / cached input / output tokens. A 200-question test pass with retrieval context, plus a judge pass, plus four system variants, should land in the tens of dollars if reasoning effort stays at `low` for judging and `medium` for answering. Long reasoning traces are the thing that blows the budget. Record token usage on every run.

API key: copy `.env.example` to `.env` and set `XAI_API_KEY`. Never commit `.env`.

## Data

### Why this dataset

Qasper is question answering over NLP papers. Each question has annotator answers and the evidence sentences those annotators used. That gives retrieval a real label: a retrieved chunk is relevant when it overlaps a gold evidence string. You do not have to ask the model whether its own retrieval “looks relevant.”

Use the **validation** split only. Sample from it, then cut a dev/test split yourself. Do not tune prompts on the test papers.

The full dataset is larger than this project needs. Start with 40 papers and every question attached to those papers (expect on the order of 120–200 questions). Scale only after the pipeline is reproducible.

### How a row is shaped

Qasper nests several annotators under each question. Flatten that before anything else.

- Treat the question as **unanswerable** when a majority of annotators set `unanswerable`.
- Otherwise collect the union of `extractive_spans`, any `free_form_answer`, and the yes/no label when present.
- Keep every annotator’s `evidence` strings. A chunk is gold for that question when normalized token overlap with any evidence string is at least 0.5.
- Drop figure and table captions from v1. Scoring evidence that lives only in an image needs a different pipeline.

`answer_type` on each flattened question:

| Type | How it is scored later |
| --- | --- |
| `yes_no` | Exact match on yes or no. |
| `extractive` | Token F1 against the best gold span. |
| `abstractive` | Judge score, after the human calibration set. |
| `unanswerable` | Correct only if the model abstains. |

### Files

Raw paper text and indexes are generated locally and gitignored. The committed eval artifact is the question file and a short note on how evidence was aligned. Anyone cloning the repo rebuilds the corpus with the dataset script.

```text
data/
  raw/                         # Hugging Face download cache pointer, gitignored
  corpus/papers.jsonl          # one paper per line, gitignored
  chunks/chunks.jsonl          # retrieval units, gitignored
  eval/questions.jsonl         # frozen questions, committed
  eval/alignment_report.md     # how many questions had zero gold chunks, committed
  index/                       # BM25 + LanceDB, gitignored
  runs/<run_id>/               # predictions, metrics, token usage, gitignored
```

`data/eval/questions.jsonl` fields:

```json
{
  "question_id": "string",
  "paper_id": "string",
  "question": "string",
  "answer_type": "yes_no | extractive | abstractive | unanswerable",
  "gold_answers": ["string"],
  "yes_no": true,
  "gold_evidence": ["exact evidence strings from annotators"],
  "split": "dev | test"
}
```

`data/chunks/chunks.jsonl` fields:

```json
{
  "chunk_id": "paper_id:s03:c02",
  "paper_id": "string",
  "section": "Methods",
  "text": "section title plus paragraph text",
  "token_count": 380
}
```

Predictions, one JSON object per question:

```json
{
  "question_id": "string",
  "system": "hybrid",
  "retrieved": [{"chunk_id": "string", "score": 0.0}],
  "answer": "string",
  "citations": ["chunk_id"],
  "abstained": false,
  "usage": {"input_tokens": 0, "output_tokens": 0}
}
```

### Build steps

1. Load `allenai/qasper` validation with the `datasets` library.
2. Group questions by `paper_id`. Sample 40 papers with a fixed seed. Stratify so the set still contains unanswerable, yes/no, and extractive questions. Write down the seed in the config.
3. Split papers 50/50 into `dev` and `test`. Split by paper, never by question.
4. Write `papers.jsonl` with `paper_id`, `title`, `abstract`, and sectioned paragraphs.
5. Chunk each section into windows of about 400 tokens, 80 tokens of overlap, and prefix every chunk with the paper title and section name. Approximate tokens with `cl100k_base` and say so in the report. The xAI tokenizer will not match that count exactly, and chunk size is a setting, not a claim about billing.
6. Align gold evidence to chunk ids. Write `alignment_report.md`: share of questions with at least one gold chunk, and the list of question ids that aligned to nothing. Fix the aligner before trusting retrieval metrics. Questions with no aligned chunk stay in a separate bucket and are not used for recall.
7. Freeze `questions.jsonl`. After this file is written, new questions go in a new file (`questions_v2.jsonl`), they do not get edited into the old one.

Check the dataset card before you publish the repo. Commit scripts and question records. Leave paper full text out of git.

### What you must not do with the data

- Do not let Grok write the gold answers. Gold answers and evidence come from Qasper annotators.
- Do not add adversarial questions from the model unless you have read the paper and labeled them yourself. Those stay in a side file until that review exists.
- Do not peek at test-paper metrics while editing the prompt. Dev is for that. Test is one shot per system, then the table.

Parametric memory is part of the experiment, not a nuisance to hide. Grok 4.7’s cutoff is May 2026, and many of these papers are older than that, so a closed-book run will get some answers right. That baseline is how you show the index is doing work.

## System

```text
question
  -> retrieve top k chunks from the same paper
  -> grok-4.7 answers from those chunks only
  -> JSON: answer, citation chunk ids, abstained
  -> eval against gold evidence, gold answer, and abstention label
```

Retrieval is **within the paper** the question was written about. Qasper questions assume that paper. Cross-paper search is a later experiment; mixing papers in v1 confuses a miss with a design choice.

Retrieval variants:

1. **Closed book.** No chunks. The prompt says the model has no document. This is the memorization baseline.
2. **BM25.** Query against chunks from that paper.
3. **Dense.** Embed the query with a `query: ` prefix. Passages were embedded with a `passage: ` prefix. Cosine top-k.
4. **Hybrid.** Reciprocal rank fusion of BM25 and dense, constant 60.

Generation rules, same for every retrieved variant:

- System prompt: answer only from the provided chunks. Cite chunk ids. If the chunks do not support an answer, abstain. Do not fill gaps from prior knowledge.
- User message: the question plus the chunks, each wrapped with its `chunk_id`.
- Response shape: a JSON object with `answer` (string), `citations` (array of chunk ids that appeared in the prompt), and `abstained` (boolean). Use the API’s structured output when the account supports it. If parsing fails, count the example as a format error, not as a free-text success.
- Reasoning effort `medium` for the answering runs. Keep it fixed across the four systems. An effort sweep is a separate experiment, on dev only.
- `temperature` at the API default for reasoning models, and the same value in every run. Do not retune it per system.

Call pattern:

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.x.ai/v1", api_key=api_key)
response = client.responses.create(
    model="grok-4.7",
    input=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ],
)
```

Store the response id, the parsed JSON, and token usage. On a format failure, store the raw text too.

## Evaluation

Run retrieval metrics on every system that retrieves. Run answer metrics on all four.

### Retrieval

Computed only on answerable questions that have at least one gold chunk.

- **Hit@k** — share of questions whose top k contains at least one gold chunk. Report k = 3, 5, and 10. The generator sees k = 5 unless a config says otherwise.
- **Recall@k** — gold chunks recovered divided by gold chunks, micro-averaged.
- **MRR** — reciprocal rank of the first gold chunk. Unhit questions contribute 0.

### Answers

- **Abstention matrix** — rows are gold answerable vs unanswerable, columns are answered vs abstained. Report all four cells. A model that always abstains must look bad in the answerable-and-abstained cell.
- **Yes/no accuracy** — exact match, on questions where the model did not abstain. Abstaining on a yes/no question is incorrect.
- **Extractive token F1** — max F1 over gold spans, same abstention rule.
- **Citation precision** — cited ids that are gold chunks, divided by cited ids. Citations that were not in the prompt are invalid and count against precision.
- **Citation recall** — gold chunks the model cited, divided by gold chunks, on non-abstained answerable questions.
- **Format error rate** — unparseable output, or citations that are not from the supplied chunks.
- **Faithfulness** — judge label: every claim in `answer` is supported by at least one cited chunk. An answer can be faithful to the wrong passage. That is a retrieval failure showing up as a wrong answer, and the retrieval metrics already cover it. Keep the two numbers separate.
- **Abstractive correctness** — judge label, binary, calibrated below. Score 0 when the model abstains on an answerable question.
- **Leakage count** — unanswerable questions the model answers anyway, plus answerable questions where the answer is judged correct and no citation supports it. This is the “it knew the paper already” bucket.

### Judge

The judge is also `grok-4.7`, in a separate call, reasoning effort `low`. It sees the question, the gold answers, the model answer, and the text of the cited chunks. It does not see retrieved-but-uncited chunks. It returns JSON: `faithful` (bool), `correct` (bool), `unsupported_claims` (int).

Before quoting judge numbers, hand-label 30 dev examples (a mix of faithful, wrong, and abstentions). Publish agreement with the judge on that set in the write-up. If agreement is weak, fix the judge prompt and re-label. Do not silently switch judges.

The judge never runs on the same response object as the generator, and its prompt is stored in the repo next to the generator prompt so a reviewer can see both.

## Experiments to run

Do these in order. Stop when the test table is filled. Extra sweeps belong on dev.

| Run | System | What it tells you |
| --- | --- | --- |
| 1 | Closed book | How often Grok already knows the answer with no document. |
| 2 | BM25, k = 5 | Lexical floor. Strong when the question repeats paper wording. |
| 3 | Dense, k = 5 | Whether embeddings beat BM25 on paraphrased questions. |
| 4 | Hybrid, k = 5 | The system you would ship if it wins on dev. |
| 5 | Best of 2–4, chunk size 250 and 700 | Whether the 400-token default was an accident. Dev only, then one test rerun of the winner if it clearly wins. |

Report cost next to quality: input tokens, output tokens, and dollars, using the price table above. A hybrid system that gains two points of hit rate and doubles spend is a real finding.

Primary comparison for the write-up is hybrid versus closed book, on the test split, with the abstention matrix and citation precision side by side. Hit rate alone is not the result.

## Repo layout to add when you build

```text
grounded-rag/
  README.md
  .env.example
  .gitignore
  pyproject.toml
  configs/default.yaml
  prompts/answer.md
  prompts/judge.md
  src/grounded_rag/
    data.py          # download, flatten, split, align evidence
    chunk.py
    index.py         # bm25 + lancedb
    generate.py      # grok-4.7 responses
    evaluate.py
    judge.py
  tests/
    test_alignment.py
    test_metrics.py
```

Tests to write before the model calls exist:

- Evidence alignment: a chunk that contains the evidence string is gold; a chunk with a shared word and nothing else is not.
- Metrics: hand-built retrieved lists with a known hit rate, MRR, and citation precision.
- Parser: valid JSON, missing fields, and a citation id that was not in the prompt.

## Two-week schedule

**Days 1–2.** Flatten Qasper, sample 40 papers, write `questions.jsonl`, chunk, align evidence, commit the alignment report. No API calls.

**Days 3–4.** BM25 index and retrieval metrics on dev. Unit tests for alignment and metrics.

**Days 5–6.** Embed chunks, dense index, hybrid fusion. Dev retrieval table for the three retrievers.

**Days 7–8.** Grok answering prompt, JSON parsing, citation checks, dev generations for BM25 and hybrid. Log tokens.

**Days 9–10.** Judge prompt, 30-example human audit, faithfulness and correctness on dev.

**Days 11–12.** Closed-book and the remaining variants. Freeze prompts. Run each system once on test.

**Days 13–14.** Results section in this README: the test table, one error analysis (ten misses, categorized), cost, and the judge agreement number.

## Results

Fill this in after the test run. Leave it empty until then.

| System | Hit@5 | MRR | Citation precision | Abstain accuracy | Correctness | Faithfulness | Format errors | $ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Closed book | — | — | — | | | | | |
| BM25 | | | | | | | | |
| Dense | | | | | | | | |
| Hybrid | | | | | | | | |

Judge agreement on the 30 hand-labeled dev examples:

- Faithfulness: 
- Correctness: 

Error notes (ten test misses): retrieval miss, bad citation, parametric answer on an unanswerable question, or format failure.

## Risks

- **Evidence alignment is wrong.** Retrieval numbers will look random. The alignment report and the unit test are there to catch this before any Grok spend.
- **The model answers from memory and cites a vaguely related chunk.** Citation precision and the leakage count exist for that case. The closed-book column keeps it visible.
- **The judge is lenient.** The 30-example audit is required before the test table is final.
- **Reasoning effort burns the budget.** Cap dev runs, store usage, and keep judge effort at `low`.
- **Embedding model id moves.** Read `GET /v1/embedding-models` at the start of a run and write the returned id into the run config. Do not mix vectors from two model ids in one index.
