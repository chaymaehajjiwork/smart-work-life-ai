{{ config(materialized='view') }}

-- Identifies back-to-back meeting streaks (gaps under the configured recovery threshold).
with ordered as (
    select
        event_id,
        event_date,
        start_ts,
        end_ts,
        duration_minutes,
        category,
        lag(end_ts) over (partition by event_date order by start_ts) as previous_end_ts
    from {{ ref('stg_schedule_events') }}
    where category = 'meeting'
),
flagged as (
    select
        *,
        case
            when previous_end_ts is null then 1
            when (julianday(start_ts) - julianday(previous_end_ts)) * 1440.0 >= {{ var('min_recovery_minutes') }} then 1
            else 0
        end as is_run_start
    from ordered
),
grouped as (
    select *, sum(is_run_start) over (partition by event_date order by start_ts rows unbounded preceding) as run_id
    from flagged
)
select
    event_date,
    run_id,
    min(start_ts) as run_start_ts,
    max(end_ts) as run_end_ts,
    count(*) as meetings_in_run,
    sum(duration_minutes) as meeting_minutes,
    max((julianday(run_end_ts) - julianday(run_start_ts)) * 1440.0) as run_span_minutes
from grouped
group by event_date, run_id
