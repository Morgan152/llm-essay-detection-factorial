import shutil
import pandas as pd

CORPUS = "data/corpus.parquet"
shutil.copy(CORPUS, "data/corpus_backup.parquet")  # safety backup

df = pd.read_parquet(CORPUS)
# Drop ALL source_dependent rows (human + LLM) so 01_generate_corpus_2.py
# reloads the human rows with the new full reading-passage prompts.
df_clean = df[df["topic"] != "source_dependent"].reset_index(drop=True)
df_clean.to_parquet(CORPUS, index=False)

print(f"Kept {len(df_clean)} rows (dropped {len(df) - len(df_clean)} source_dependent rows).")