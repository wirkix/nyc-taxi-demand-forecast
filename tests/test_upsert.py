import datetime as dt

import numpy as np
import pandas as pd

from load.db import SCHEMA_PATH, split_statements
from load.upsert import build_upsert_sql, dataframe_rows


def test_build_upsert_sql_updates_only_non_key_columns():
    sql = build_upsert_sql(
        "fact_hourly_pickups", ["pickup_hour", "zone_id", "trips"], ["pickup_hour", "zone_id"]
    )
    assert sql == (
        'INSERT INTO "fact_hourly_pickups" ("pickup_hour", "zone_id", "trips") '
        'VALUES (%s, %s, %s) ON CONFLICT ("pickup_hour", "zone_id") '
        'DO UPDATE SET "trips" = EXCLUDED."trips"'
    )


def test_build_upsert_sql_all_key_table_does_nothing_on_conflict():
    sql = build_upsert_sql("t", ["a", "b"], ["a", "b"])
    assert sql.endswith('ON CONFLICT ("a", "b") DO NOTHING')


def test_dataframe_rows_converts_to_plain_python():
    df = pd.DataFrame(
        {
            "hour": pd.to_datetime(["2026-07-01 08:00"]),
            "trips": np.array([5], dtype="int64"),
            "avg": [np.nan],
        }
    )
    [row] = dataframe_rows(df)
    assert row == (dt.datetime(2026, 7, 1, 8), 5, None)
    assert type(row[1]) is int


def test_schema_statements_all_have_primary_keys():
    statements = split_statements(SCHEMA_PATH.read_text(encoding="utf-8"))
    tables = [s for s in statements if s.startswith("CREATE TABLE")]
    assert len(tables) == 8
    # The upsert's ON CONFLICT targets the PK -- a table without one can't load.
    assert all("PRIMARY KEY" in s for s in tables)
