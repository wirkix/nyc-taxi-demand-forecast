"""Idempotent bulk upsert via INSERT ... ON CONFLICT DO UPDATE.

Re-running any extract (a month TLC republished with corrections, an
overlapping weather window) overwrites rows in place instead of erroring
or duplicating. Uses the DBAPI cursor's executemany: psycopg 3 sends the
rows in pipeline mode, so a chunk costs about one round trip rather than
one per row.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd
from sqlalchemy.engine import Engine

CHUNK_ROWS = 5000


def build_upsert_sql(table: str, columns: Sequence[str], key_columns: Sequence[str]) -> str:
    cols = ", ".join(f'"{c}"' for c in columns)
    placeholders = ", ".join(["%s"] * len(columns))
    keys = ", ".join(f'"{c}"' for c in key_columns)
    updates = [c for c in columns if c not in key_columns]
    # A table that's all key columns has nothing to update.
    action = (
        "DO UPDATE SET " + ", ".join(f'"{c}" = EXCLUDED."{c}"' for c in updates)
        if updates
        else "DO NOTHING"
    )
    return f'INSERT INTO "{table}" ({cols}) VALUES ({placeholders}) ON CONFLICT ({keys}) {action}'


def _clean(value):
    # NaN/NaT -> NULL; numpy scalars -> Python scalars psycopg can adapt.
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if hasattr(value, "item"):
        return _clean(value.item())
    return value


def dataframe_rows(df: pd.DataFrame) -> list[tuple]:
    return [tuple(_clean(v) for v in row) for row in df.itertuples(index=False, name=None)]


def upsert_dataframe(
    engine: Engine,
    table: str,
    df: pd.DataFrame,
    key_columns: Sequence[str],
    chunk_rows: int = CHUNK_ROWS,
) -> int:
    if df.empty:
        return 0
    sql = build_upsert_sql(table, list(df.columns), key_columns)
    rows = dataframe_rows(df)
    raw = engine.raw_connection()
    try:
        cursor = raw.cursor()
        for start in range(0, len(rows), chunk_rows):
            cursor.executemany(sql, rows[start : start + chunk_rows])
            raw.commit()
        cursor.close()
    finally:
        raw.close()
    return len(rows)
