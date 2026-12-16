#!/usr/bin/env python3
"""Turns one business's raw files into Parquet tables and a catalog.md the model can read.

Plumbing, not LLM knowledge: this is the short version. The original repo's preprocess.py (843 lines)
also parses Vietnamese dates and numbers, drops total rows and repeated headers, and flags repeated
lines. Those are added later, when a lecture needs them.
"""
import argparse
import pathlib
import re
import sqlite3
import unicodedata

import openpyxl
import pandas as pd


def slug(text):
    """'Đơn hàng T1' -> 'don_hang_t1': a safe table name."""
    text = unicodedata.normalize("NFKD", str(text).replace("đ", "d").replace("Đ", "D"))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_") or "table"


def find_header(rows):
    """Index of the first row that is filled like a header; rows above it are report titles."""
    width = max((sum(v is not None for v in row) for row in rows), default=0)
    for index, row in enumerate(rows):
        if sum(v is not None for v in row) >= max(2, 0.7 * width):
            return index
    return 0


def read_sheet(sheet):
    rows = [tuple(v.strip() if isinstance(v, str) and v.strip() else (None if isinstance(v, str) else v) for v in row)
            for row in sheet.iter_rows(values_only=True)]
    if not rows:
        return None
    header = find_header(rows[:12])
    names = [str(v) if v is not None else f"unnamed_{i}" for i, v in enumerate(rows[header])]
    body = [tuple(row[:len(names)]) + (None,) * (len(names) - len(row)) for row in rows[header + 1:]]
    return pd.DataFrame(body, columns=names, dtype=object)


def read_csv(path):
    for encoding in ("utf-8-sig", "cp1258", "latin-1"):  # old Vietnamese files are often cp1258
        try:
            return pd.read_csv(path, dtype=object, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path.name}")


def read_tables(folder):
    """Yields (file name, sheet name, DataFrame) for every sheet, csv and sqlite table."""
    for path in sorted(folder.iterdir()):
        suffix = path.suffix.lower()
        try:
            if suffix == ".xlsx":
                book = openpyxl.load_workbook(path, read_only=True, data_only=True)
                for name in book.sheetnames:
                    frame = read_sheet(book[name])
                    if frame is not None:
                        yield path.name, name, frame
            elif suffix == ".csv":
                yield path.name, "", read_csv(path)
            elif suffix in (".sqlite", ".db", ".sqlite3"):
                with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
                    names = [r[0] for r in connection.execute("select name from sqlite_master where type='table'")]
                    for name in names:
                        yield path.name, name, pd.read_sql_query(f'select * from "{name}"', connection).astype(object)
        except Exception as error:  # one broken file must not stop the business
            print(f"{folder.name}/{path.name}: skipped ({type(error).__name__}: {str(error)[:100]})", flush=True)


def describe(name, frame, sources):
    """Catalog entry of one table: its size, then every column with a few example values."""
    lines = [f"### {name}  ({len(frame)} rows)", f"from: {', '.join(sorted(sources)[:6])}"]
    for column in frame.columns:
        values = frame[column].dropna().astype(str)
        blank = 1 - len(values) / max(1, len(frame))
        shown = ", ".join(v[:24] for v in values.unique()[:4])
        lines.append(f"- {column}: {values.nunique()} distinct, e.g. {shown}" + (f"; {blank:.0%} blank" if blank > 0.005 else ""))
    return "\n".join(lines)


def process_business(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = {}  # sheets with the same columns (for example one sheet per month) become one table
    for file, sheet, frame in read_tables(folder):
        groups.setdefault(tuple(sorted(frame.columns)), []).append((file, sheet, frame))
    used, catalog = set(), []
    for members in groups.values():
        file, sheet = members[0][:2]
        name = slug(pathlib.Path(file).stem if len(members) > 1 or not sheet or sheet.lower().startswith("sheet") else sheet)
        while name in used:
            name += "_x"
        used.add(name)
        table = pd.concat([m[2] for m in members], ignore_index=True)
        table = table.astype(object).where(table.notna(), None).map(lambda v: None if v is None else str(v))  # one type per column
        table.to_parquet(out / f"{name}.parquet", index=False)
        catalog.append(describe(name, table, {f"{m[0]}:{m[1]}" if m[1] else m[0] for m in members}))
    (out / "catalog.md").write_text("Tables of this business (raw text, nothing cleaned yet):\n\n" + "\n\n".join(catalog), encoding="utf8")
    return folder.name, len(groups)


def process_split(split, cache):
    """Preprocesses every business folder of a split into cache/<business_id>/."""
    results = []
    for folder in sorted(p for p in (split / "data").iterdir() if p.is_dir()):
        if not (cache / folder.name / "catalog.md").exists():
            results.append(process_business(folder, cache / folder.name))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split")
    parser.add_argument("--cache", required=True)
    options = parser.parse_args()
    for business, tables in process_split(pathlib.Path(options.split), pathlib.Path(options.cache)):
        print(business, "tables", tables)