{{ config(materialized='table') }}

-- Daily cognitive load mart. Weights mirror src/ml/feature_store.py (linear v1 model).
with events as (
    select * from {{ ref('stg_schedule_events') }}
),
runs as (
    select * from {{ ref('int_meeting_runs') }}
),
behavior as (
    select
        event_date,
        avg(case when kind = 'sleep_hours' then value end) as sleep_hours,
        avg(case when kind = 'mood' then value end) as mood_proxy,
        avg(case when kind = 'interruptions' then value end) as interruptions,
        avg(case when kind = 'hrv_ms' then value end) as hrv_ms
    from {{ ref('stg_behavior_events') }}
    group by event_date
),
daily as (
    select
        event_date,
        sum(case when category = 'meeting' then duration_minutes else 0 end) / 60.0 as meeting_hours,
        sum(case when category = 'focus' then duration_minutes else 0 end) / 60.0 as focus_hours,
        sum(duration_minutes) / 60.0 as scheduled_hours,
        count(*) as event_count
    from events
    group by event_date
),
load as (
    select
        d.event_date,
        d.meeting_hours,
        d.focus_hours,
        d.scheduled_hours,
        coalesce(max(r.run_span_minutes), 0) / 60.0 as consecutive_meeting_hours,
        coalesce(b.sleep_hours, {{ var('healthy_sleep_hours') }}) as sleep_hours,
        coalesce(b.mood_proxy, 3.5) as mood_proxy,
        coalesce(b.interruptions, 4.0) as interruptions,
        coalesce(b.hrv_ms, 65.0) as hrv_ms,
        round(
            20.0
            + 5.5 * (d.meeting_hours - {{ var('healthy_meeting_hours') }})
            + 7.0 * (coalesce(max(r.run_span_minutes), 0) / 60.0 - 1.0)
            - 3.5 * (d.focus_hours - 2.0)
            - 4.2 * (coalesce(b.sleep_hours, {{ var('healthy_sleep_hours') }}) - {{ var('healthy_sleep_hours') }})
            - 2.5 * (coalesce(b.mood_proxy, 3.5) - 3.5)
            , 2) as cognitive_load_score
    from daily d
    left join runs r on r.event_date = d.event_date
    left join behavior b on b.event_date = d.event_date
    group by d.event_date, d.meeting_hours, d.focus_hours, d.scheduled_hours,
             b.sleep_hours, b.mood_proxy, b.interruptions, b.hrv_ms
)
select
    *,
    case
        when cognitive_load_score < 35 then 'low'
        when cognitive_load_score < 60 then 'moderate'
        when cognitive_load_score < 80 then 'high'
        else 'critical'
    end as severity,
    'cognitive-load-linear-v1' as model_version,
    current_timestamp as computed_at
from load
