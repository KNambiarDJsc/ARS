# Edge Cache Rollout — Post-Implementation Review

Document version: 1.0
Date: 2026-03-14
Owner: Platform Infrastructure

## Background

The edge cache was introduced to reduce origin load during regional traffic
peaks. Before the rollout, the origin fleet absorbed every cache miss
directly, and the read path degraded sharply once concurrent sessions
passed roughly 40,000.

## Scope

The rollout covered the three highest-traffic regions and deliberately
excluded the batch export path, which has a different access pattern and
no latency requirement worth defending.

## Measurements

Measurements were taken over a fourteen-day window following full
deployment, compared against the fourteen days immediately before.

| Metric | Before | After | Change |
|---|---|---|---|
| p50 read latency | 84 ms | 31 ms | -63% |
| p95 read latency | 412 ms | 96 ms | -77% |
| Origin requests per second | 18,400 | 5,900 | -68% |
| Cache hit rate | n/a | 0.87 | n/a |
| Monthly infrastructure cost | $46,000 | $38,500 | -16% |

The cache hit rate stabilized at 0.87 after the first four days. The
initial two days are excluded from the table because the cache was still
filling and the numbers reflect warm-up rather than steady state.

## Failure modes observed

Two incidents occurred during the window. Both were stale-content
incidents caused by a purge request that did not propagate to one region,
and neither caused an outage. Time to detection was 11 minutes in the
first case and 4 minutes in the second, after alerting was tightened.

## Conclusion

The main conclusion of this review is that the edge cache rollout achieved
its objective: p95 read latency fell by 77% and origin load fell by 68%,
at a 16% reduction in monthly infrastructure cost. The rollout is approved
for extension to the remaining regions in the next quarter, on the
condition that purge propagation is made verifiable before that work
begins.

## Recommendations

1. Make purge propagation verifiable per region before extending the
   rollout.
2. Leave the batch export path on the origin; it gains nothing from the
   cache.
3. Re-measure after the remaining regions are added — these numbers
   describe three regions, not the whole fleet.
