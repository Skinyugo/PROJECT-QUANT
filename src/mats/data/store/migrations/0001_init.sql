-- Point-in-time fact tables. Every row is one revision of one key; rows are never updated in place.

CREATE TABLE IF NOT EXISTS bars (
    instrument_id  text             NOT NULL,
    interval       text             NOT NULL,
    source         text             NOT NULL,
    event_time     timestamptz      NOT NULL,  -- bar end
    available_at   timestamptz      NOT NULL,  -- when our live pipeline would have had it
    revision       integer          NOT NULL,
    open           double precision NOT NULL,
    high           double precision NOT NULL,
    low            double precision NOT NULL,
    close          double precision NOT NULL,
    volume         double precision,
    vwap           double precision,
    trade_count    bigint,
    bid_close      double precision,
    ask_close      double precision,
    quality_flags  integer          NOT NULL DEFAULT 0,
    ingested_at    timestamptz      NOT NULL,
    PRIMARY KEY (instrument_id, interval, source, event_time, revision),
    CONSTRAINT bars_available_after_end CHECK (available_at >= event_time),
    CONSTRAINT bars_revision_non_negative CHECK (revision >= 0)
);

CREATE INDEX IF NOT EXISTS bars_as_of_idx
    ON bars (instrument_id, interval, source, event_time, available_at DESC, revision DESC);

CREATE TABLE IF NOT EXISTS observations (
    series_id      text             NOT NULL,
    source         text             NOT NULL,
    event_time     timestamptz      NOT NULL,  -- reference period or observation instant
    available_at   timestamptz      NOT NULL,  -- release time of this vintage
    revision       integer          NOT NULL,
    value          double precision,
    quality_flags  integer          NOT NULL DEFAULT 0,
    ingested_at    timestamptz      NOT NULL,
    PRIMARY KEY (series_id, source, event_time, revision),
    CONSTRAINT observations_revision_non_negative CHECK (revision >= 0)
);

CREATE INDEX IF NOT EXISTS observations_as_of_idx
    ON observations (series_id, source, event_time, available_at DESC, revision DESC);

CREATE TABLE IF NOT EXISTS corporate_actions (
    instrument_id  text             NOT NULL,
    action_type    text             NOT NULL CHECK (action_type IN ('split', 'cash_dividend')),
    ex_date        date             NOT NULL,
    source         text             NOT NULL,
    available_at   timestamptz      NOT NULL,  -- announcement, or a conservative fallback
    revision       integer          NOT NULL,
    split_ratio    double precision,          -- new shares per old share (4-for-1 = 4.0)
    cash_amount    double precision,          -- per share, in currency
    currency       text,
    quality_flags  integer          NOT NULL DEFAULT 0,
    ingested_at    timestamptz      NOT NULL,
    PRIMARY KEY (instrument_id, action_type, ex_date, source, revision),
    CONSTRAINT corporate_actions_revision_non_negative CHECK (revision >= 0)
);

CREATE TABLE IF NOT EXISTS quality_events (
    id             bigserial   PRIMARY KEY,
    subject        text        NOT NULL,  -- instrument or series id
    check_name     text        NOT NULL,
    severity       text        NOT NULL CHECK (severity IN ('info', 'warning', 'error')),
    event_time     timestamptz,           -- the affected bar or observation, if any
    detected_at    timestamptz NOT NULL,
    detail         jsonb       NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS quality_events_subject_idx ON quality_events (subject, detected_at DESC);
