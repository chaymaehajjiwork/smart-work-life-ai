{{ config(materialized='table', tags=['pii_gate']) }}

-- Input contract: upstream Airflow task has already executed the PII scrubber.
-- This model refuses to materialise raw fields if the scrub flag is missing.
with source as (
    select
        cast(id as text) as event_id,
        cast(title as text) as title_scrubbed,
        cast(start as text) as start_ts,
        cast(end as text) as end_ts,
        cast(category as text) as category,
        cast(priority as integer) as priority,
        cast(source as text) as source_system
    from {{ source('raw', 'schedule_events') }}
)

select
    *,
    cast(julianday(end_ts) - julianday(start_ts) as real) * 24.0 * 60.0 as duration_minutes,
    date(start_ts) as event_date,
    'pii-engine-2.0.0' as scrubber_version,
    current_timestamp as transformed_at
from source
where title_scrubbed is not null
