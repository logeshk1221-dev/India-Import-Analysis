# # 04 · SQL analysis (MySQL)
# Runs every business question in `sql/04_analysis_queries.sql` against the MySQL database and shows the result.
# The SQL file is the single source: edit a query there and re-run this notebook.
# 
# Requires MySQL with the data loaded (`python src/load_to_mysql.py`).

import re, sys
from pathlib import Path

import pandas as pd
from IPython.display import display, Markdown

sys.path.insert(0, str(Path.cwd().parent / "src"))
from db import ROOT, get_engine
from sqlalchemy import text

pd.set_option("display.max_rows", 40, "display.width", 160)
sql = (ROOT / "sql" / "04_analysis_queries.sql").read_text(encoding="utf-8")

# split the file into (title, query) blocks on the "-- Qn." headers
blocks = re.split(r"\n(?=-- Q\d+\.)", sql)[1:]
queries = []
for b in blocks:
    lines = b.strip().splitlines()
    title = " ".join(l.lstrip("- ").strip() for l in lines if l.startswith("--"))
    body = "\n".join(l for l in lines if not l.startswith("--")).strip().rstrip(";")
    queries.append((title, body))
print(len(queries), "queries")

eng = get_engine()
results = {}
with eng.connect() as con:
    for title, q in queries:
        df = pd.read_sql(text(q), con)
        results[title.split(".")[0]] = df
        display(Markdown(f"### {title}"))
        display(df)
