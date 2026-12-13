import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import ollama
from tqdm import tqdm

RAW_ASAP_PATH = Path("data/raw/asap_essays.tsv")
CORPUS_PATH = Path("data/corpus.parquet")

# Map ASAP essay_set (1-8) -> (genre, prompt_text)
ASAP_PROMPTS = {
    1: ("persuasive", "Write a letter to your local newspaper stating your opinion on the effects computers have on people. Persuade the readers to agree with you."),
    2: ("persuasive", "Write a persuasive essay to a newspaper reflecting your views on censorship in libraries. Support your position with convincing arguments."),
    3: ("source_dependent", "Write a response explaining how the features of the setting affect the cyclist in the story about riding through the desert."),
    4: ("source_dependent", "Write a response explaining why the author concludes the story with the paragraph about the winter hibiscus."),
    5: ("source_dependent", "Describe the mood created by the author in the memoir about Narciso Rodriguez's family home."),
    6: ("source_dependent", "Based on the excerpt about the mooring mast on the Empire State Building, describe the obstacles the builders faced."),
    7: ("narrative", "Write a story about a time when you were patient. Be sure to include details that show what happened."),
    8: ("narrative", "Write a true story about a time when laughter was one of the necessary ingredients in a relationship."),
}

# smoke test
# LLM_TAGS = ["gemma3:4b", "qwen3:4b"]
# MAX_HUMAN_PER_PROMPT = 25

LLM_TAGS = [
    "gemma3:4b", "gemma3:12b", "gemma4:e2b", "gemma4:e4b",
    "qwen3:4b", "qwen3:8b", "qwen3.5:4b", "qwen3.5:9b",
]
MAX_HUMAN_PER_PROMPT = 200

CHECKPOINT_EVERY = 25


def clean_llm_output(text: str) -> str:
    """Strip thinking blocks, Markdown headers, and bullet formatting."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<\|channel>thought.*?<\|end\|>", "", text, flags=re.DOTALL)
    text = re.sub(r"[#*`_>]+", "", text)
    return re.sub(r"\s+", " ", text).strip()

PASSAGES_DIR = Path("data/raw/passages")  # Place prompt_3.txt .. prompt_6.txt here

def build_full_prompt(pid: int, prompt_text: str) -> str:
    passage_file = PASSAGES_DIR / f"prompt_{pid}.txt"
    if passage_file.exists():
        passage = passage_file.read_text(encoding="utf-8").strip()
        return f"Read the following passage carefully:\n\n{passage}\n\nPrompt: {prompt_text}"
    if pid in {3, 4, 5, 6}:
        print(f"[WARNING] Missing source passage for Prompt {pid} ({passage_file}).")
    return prompt_text

def load_human_essays() -> pd.DataFrame:
    df = pd.read_csv(RAW_ASAP_PATH, sep="\t", encoding="latin-1")
    rows = []
    for pid, (genre, prompt_text) in ASAP_PROMPTS.items():
        sub = df[df["essay_set"] == pid].head(MAX_HUMAN_PER_PROMPT)
        for _, r in sub.iterrows():
            text = str(r["essay"]).strip()
            rows.append({
                "doc_id": f"human_{r['essay_id']}",
                "essay_set": int(pid),
                "topic": genre,
                "prompt": build_full_prompt(pid, prompt_text),
                "source": "human",
                "text": text,
                "word_count": len(text.split()),
            })
    return pd.DataFrame(rows)


def generate_essay(model_tag: str, prompt: str, target_words: int, temp: float) -> str:
    sys_msg = (
        f"You are a student writing an essay. Write approximately {target_words} words. "
        "Output ONLY plain paragraphs. Do NOT use titles, headers, bullet points, or Markdown."
    )
    kwargs = {
        "model": model_tag,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ],
        "options": {"temperature": temp, "num_predict": int(target_words * 1.8) + 64},
    }
    try:
        resp = ollama.chat(**kwargs, think=False)
    except TypeError:
        resp = ollama.chat(**kwargs)
    return clean_llm_output(resp["message"]["content"])


def main():
    Path("data").mkdir(exist_ok=True)
    human_df = load_human_essays()
    if CORPUS_PATH.exists():
        corpus = pd.read_parquet(CORPUS_PATH)
        existing_h = set(corpus[corpus["source"] == "human"]["doc_id"])
        new_h = human_df[~human_df["doc_id"].isin(existing_h)]
        if len(new_h) > 0:
            corpus = pd.concat([corpus, new_h], ignore_index=True)
            corpus.to_parquet(CORPUS_PATH, index=False)
        print(f"Resuming corpus ({len(corpus)} rows; {len(human_df)} target human essays).")
    else:
        corpus = human_df.copy()
        corpus.to_parquet(CORPUS_PATH, index=False)
        print(f"Initialized corpus with {len(corpus)} human essays.")

    human_df = corpus[corpus["source"] == "human"].reset_index(drop=True)
    rng = np.random.default_rng(42)

    for tag in LLM_TAGS:
        print(f"\n--- Pulling / verifying {tag} ---")
        ollama.pull(tag)

        existing_ids = set(corpus[corpus["source"] == tag]["doc_id"])
        new_rows = []

        for _, hrow in tqdm(human_df.iterrows(), total=len(human_df), desc=tag):
            doc_id = f"{tag}_{hrow['doc_id'].replace('human_', '')}"
            if doc_id in existing_ids:
                continue

            temp = float(rng.choice([0.7, 0.9, 1.0]))
            try:
                text = generate_essay(tag, hrow["prompt"], int(hrow["word_count"]), temp)
            except Exception as e:
                print(f"Error on {doc_id}: {e}. Retrying in 3s...")
                time.sleep(3)
                continue

            new_rows.append({
                "doc_id": doc_id,
                "essay_set": int(hrow["essay_set"]),
                "topic": hrow["topic"],
                "prompt": hrow["prompt"],
                "source": tag,
                "text": text,
                "word_count": len(text.split()),
            })

            if len(new_rows) >= CHECKPOINT_EVERY:
                corpus = pd.concat([corpus, pd.DataFrame(new_rows)], ignore_index=True)
                corpus.to_parquet(CORPUS_PATH, index=False)
                new_rows = []

        if new_rows:
            corpus = pd.concat([corpus, pd.DataFrame(new_rows)], ignore_index=True)
            corpus.to_parquet(CORPUS_PATH, index=False)

    print(f"\nCorpus complete: {len(corpus)} total essays saved to {CORPUS_PATH}.")


if __name__ == "__main__":
    main()