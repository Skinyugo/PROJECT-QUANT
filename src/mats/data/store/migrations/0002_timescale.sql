-- Convert the large fact tables to TimescaleDB hypertables when the extension is installed and preloaded.
-- On plain PostgreSQL (development, unit CI) this migration is a no-op, and queries behave identically.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'timescaledb')
       AND current_setting('shared_preload_libraries', true) LIKE '%timescaledb%' THEN
        CREATE EXTENSION IF NOT EXISTS timescaledb;
        PERFORM create_hypertable('bars', 'event_time', if_not_exists => TRUE, migrate_data => TRUE);
        PERFORM create_hypertable('observations', 'event_time', if_not_exists => TRUE, migrate_data => TRUE);
    END IF;
END
$$;
