{{ config(materialized='table', tags=['wearable']) }}

select
    cast(id as text) as behavior_id,
    cast(ts as text) as observed_at,
    cast(kind as text) as kind,
    cast(value as real) as value,
    cast(source as text) as source_system,
    date(ts) as event_date,
    current_timestamp as transformed_at
from {{ source('raw', 'behavior_events') }}
where kind in ('sleep_hours', 'focus_minutes', 'interruptions', 'mood', 'hrv_ms', 'screen_minutes')
