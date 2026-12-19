-- PostgreSQL schema. Idempotent: safe to run on every pipeline start.
--
-- Every table has an explicit PRIMARY KEY: load/upsert.py's
-- ON CONFLICT clause targets it, so a table without one can't be loaded.
--
-- All *_hour columns are naive NYC local wall-clock time (see
-- extract/weather.py for why that's consistent across both sources).

CREATE TABLE IF NOT EXISTS dim_zone (
    zone_id       SMALLINT     NOT NULL,
    borough       VARCHAR(32)  NOT NULL,
    zone_name     VARCHAR(64)  NOT NULL,
    service_zone  VARCHAR(32)  NOT NULL,
    PRIMARY KEY (zone_id)
);

-- Grain: one row per (hour, pickup zone) with at least one trip. Hours
-- with zero trips are absent, not stored as 0 -- forecast/features.py
-- fills them back in. ~100k rows/month; REAL (4-byte, not Postgres'
-- 8-byte FLOAT) averages keep a multi-year backfill well inside Aiven's
-- free-tier disk. No secondary (zone_id, hour) index: every reader scans
-- the whole table through the borough view, and in Postgres that index
-- cost ~5 MB/month for nothing.
CREATE TABLE IF NOT EXISTS fact_hourly_pickups (
    pickup_hour       TIMESTAMP  NOT NULL,
    zone_id           SMALLINT   NOT NULL,
    trips             INT        NOT NULL,
    avg_distance_mi   REAL       NULL,
    avg_total_amount  REAL       NULL,
    PRIMARY KEY (pickup_hour, zone_id)
);

CREATE TABLE IF NOT EXISTS weather_hourly (
    obs_hour               TIMESTAMP  NOT NULL,
    temperature_c          REAL       NULL,
    precipitation_mm       REAL       NULL,
    snowfall_cm            REAL       NULL,
    wind_speed_kmh         REAL       NULL,
    relative_humidity_pct  REAL       NULL,
    weather_code           SMALLINT   NULL,
    PRIMARY KEY (obs_hour)
);

-- Which TLC months are fully loaded, so extract.run only fetches new ones.
CREATE TABLE IF NOT EXISTS extract_log (
    source       VARCHAR(16)  NOT NULL,
    period       VARCHAR(16)  NOT NULL,
    rows_loaded  INT          NOT NULL,
    loaded_at    TIMESTAMP    NOT NULL,
    PRIMARY KEY (source, period)
);

CREATE TABLE IF NOT EXISTS forecast_runs (
    run_id         CHAR(32)   NOT NULL,
    created_at     TIMESTAMP  NOT NULL,
    train_end      TIMESTAMP  NOT NULL,
    horizon_hours  SMALLINT   NOT NULL,
    n_folds        SMALLINT   NOT NULL,
    PRIMARY KEY (run_id)
);

-- Forward forecasts for the horizon right after the latest published TLC
-- month: scoreable against actuals once the next month is published.
CREATE TABLE IF NOT EXISTS forecast_predictions (
    run_id       CHAR(32)     NOT NULL,
    series_id    VARCHAR(32)  NOT NULL,
    model        VARCHAR(32)  NOT NULL,
    target_hour  TIMESTAMP    NOT NULL,
    yhat         REAL         NOT NULL,
    PRIMARY KEY (run_id, series_id, model, target_hour)
);

-- Rolling-origin backtest predictions (kept, not just the metrics, so the
-- report can plot forecast-vs-actual per fold).
CREATE TABLE IF NOT EXISTS backtest_predictions (
    run_id       CHAR(32)     NOT NULL,
    series_id    VARCHAR(32)  NOT NULL,
    model        VARCHAR(32)  NOT NULL,
    fold         SMALLINT     NOT NULL,
    target_hour  TIMESTAMP    NOT NULL,
    y            REAL         NOT NULL,
    yhat         REAL         NOT NULL,
    PRIMARY KEY (run_id, series_id, model, fold, target_hour)
);

CREATE TABLE IF NOT EXISTS backtest_metrics (
    run_id     CHAR(32)     NOT NULL,
    series_id  VARCHAR(32)  NOT NULL,
    model      VARCHAR(32)  NOT NULL,
    fold       SMALLINT     NOT NULL,
    mae        REAL         NOT NULL,
    rmse       REAL         NOT NULL,
    wape       REAL         NOT NULL,
    PRIMARY KEY (run_id, series_id, model, fold)
);

-- Borough-level series (what the forecasts actually model). Zero-filling
-- missing hours happens later in pandas, not here.
CREATE OR REPLACE VIEW v_hourly_pickups_borough AS
SELECT f.pickup_hour, z.borough, SUM(f.trips) AS trips
FROM fact_hourly_pickups f
JOIN dim_zone z ON z.zone_id = f.zone_id
GROUP BY f.pickup_hour, z.borough;
