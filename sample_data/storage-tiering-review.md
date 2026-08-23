# Storage Tiering Review

Document version: 2.1
Date: 2026-07-02
Owner: Platform Infrastructure

## Purpose

This review covers the cold-tier migration completed in June 2026 and
restates the current read-path latency figures, which have moved since the
edge cache review published in March.

## Cold-tier migration

Objects untouched for more than 90 days were migrated to the cold tier.
The migration moved 214 TB and completed in nine days with no data loss.
Restore latency from the cold tier is between 3 and 12 seconds, which is
acceptable for the archival access pattern but not for the read path.

## Current read-path latency

Read-path latency has regressed slightly since March. The p95 read latency
is now 118 ms, up from the 96 ms recorded in the edge cache review. The
regression is attributed to the additional tier lookup on cache miss, not
to the cache itself, whose hit rate is unchanged at 0.87.

| Metric | March 2026 | July 2026 |
|---|---|---|
| p95 read latency | 96 ms | 118 ms |
| Cache hit rate | 0.87 | 0.87 |
| Monthly storage cost | $38,500 | $24,200 |

## Cost outcome

Monthly storage cost fell from $38,500 to $24,200, a 37% reduction. This
is the largest single infrastructure saving recorded this year.

## Conclusion

The cold-tier migration succeeded on cost and failed to hold latency
exactly flat: storage cost fell 37% while p95 read latency rose from 96 ms
to 118 ms. The 22 ms regression is judged an acceptable trade for the
saving, but the tier lookup on cache miss should be made asynchronous
before any further tiering work.

## Open items

1. Make the cold-tier lookup asynchronous on cache miss.
2. Confirm whether the 118 ms p95 holds through the next traffic peak.
3. Supersedes the p95 figure published in the March edge cache review.
