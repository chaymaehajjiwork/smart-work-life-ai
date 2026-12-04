# dbt: cognitive metrics

Models follow staging -> intermediate -> mart layering:

| Layer | Model | Purpose |
| --- | --- | --- |
| staging | `stg_schedule_events` | typed, PII-scrubbed schedule events |
| staging | `stg_behavior_events` | typed wearable/behavioral stream |
| intermediate | `int_meeting_runs` | back-to-back meeting streak detection |
| marts | `fct_cognitive_load` | daily score with explicit feature columns |

Run locally:

```bash
export DBT_SQLITE_PATH=$PWD/data/worklife.db
dbt deps --project-dir dbt_project
dbt run --project-dir dbt_project --profiles-dir dbt_project
dbt test --project-dir dbt_project --profiles-dir dbt_project
```

`expectations/*.json` are the Great Expectations contracts used by
`src/governance/quality.py` before dbt execution. They are declarative and can also be
loaded by a GE Data Context in production (`ExpectationSuite.to_ge_suite()`).
