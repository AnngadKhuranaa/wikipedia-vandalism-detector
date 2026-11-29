# Wikimedia EventStreams — investigation notes

Probed on **2026-11-29, 11:30–11:45 UTC** (a Sunday, so a fairly quiet period) with
`Revert/0.1 (<project url>; <contact email>)` as User-Agent. Base URL:
`https://stream.wikimedia.org/v2/stream/<stream>`. Every stream is global (all wikis,
all namespaces), and the server offers **no filtering**, so we filter on our side.

## Streams compared

| | `recentchange` | `mediawiki.revision-create` | `mediawiki.page_change.v1` |
|---|---|---|---|
| Total rate (all wikis) | ~32 ev/s | ~18 ev/s | ~18 ev/s |
| enwiki ns 0 edits | 0.75/s | 0.77/s | **0.63–0.75/s** |
| Event kinds | edit, new, log, categorize | revision only | edit, create, delete, move, … |
| `page_id` | **missing** | yes | yes (also the Kafka key upstream: `meta.key.page_id`) |
| Old and new length | `length.old/new` | new only (`rev_len`) | `prior_state.revision.rev_size` / `revision.rev_size` |
| User detail | name, `bot` | groups, edit count, registration, `user_is_bot` | same, plus `is_temp`, `is_system`, global edit count |
| **Revert info** | comment text only | none | **`revision.revert` object** |

`rev_is_revert` does not exist in any of the three streams.
`mediawiki.revision-create` has no revert fields at all. `recentchange` only has the edit
comment (e.g. "Reverted 1 edit by …"), which depends on wording and misses manual reverts.

## Decision: use `mediawiki.page_change.v1`

1. It is the only stream with structured revert data, which we need for `is_revert` and
   `reverted_rev_ids` (SPEC §7), for the edit-war detector (§9) and for auto labels (§8).
2. It has `page_id`, which we use as the key for `edits.raw` (SPEC §6). `recentchange`
   would need an extra API lookup for each event.
3. It has the old and new size in the same event, so there is no API call to compute
   `byte_delta`.
4. Its performer block (edit count, registration date, groups, temp/bot flags) gives
   Stage 1 features for free.
5. It sends about half as many events as `recentchange` (no `categorize` or `log` noise),
   so it costs less bandwidth and JSON parsing.

Cost: the events are bigger (~3 KB, because the editor block is repeated in `revision`
and `prior_state`). At ~18 ev/s that is fine.

## Fields we use (`page_change.v1`, `page_change_kind == "edit"`)

```
meta.id                    uuid of the event
meta.domain                "canary" for synthetic health-check events, skip these
wiki_id                    "enwiki"
page_change_kind           edit | create | delete | move | undelete | visibility_change
page.page_id, page.page_title (underscores), page.namespace_id, page.is_redirect
performer.user_text, user_id, is_temp, is_bot, is_system, groups[], edit_count,
          registration_dt, first_edit_dt
revision.rev_id, rev_parent_id, rev_dt, rev_size, is_minor_edit, comment,
         is_comment_visible, rev_sha1
revision.revert.{method, is_exact, rev_original_id, rev_original_dt,
                 rev_reverted_oldest_id, rev_reverted_newest_id}   (only on reverts)
prior_state.revision.rev_size                                       (old length)
```

In 5 minutes of enwiki ns 0 edits (190 events): 5 bots, 27 minor, **27 temp accounts**,
0 without `user_id`, 0 without `prior_state`, 0 hidden comments.

## Detecting reverts

When MediaWiki classifies an edit as a revert, `revision.revert` is present:

```json
"revert": {"method": "undo", "is_exact": true,
           "rev_original_id": 1383059438, "rev_original_dt": "2026-10-31T19:41:53Z",
           "rev_reverted_oldest_id": 1388677861, "rev_reverted_newest_id": 1388677861}
```

- `method` is `rollback`, `undo` or `manual`. A `manual` revert is an edit that restores an
  earlier revision's exact content (matched by SHA-1). These are the same signals behind
  the `mw-rollback` / `mw-undo` / `mw-manual-revert` tags. Observed in 5 minutes: 7 reverts
  (4 manual, 2 undo, 1 rollback), about 3.7% of edits.
- The reverted revisions are given as a **range** (oldest to newest), not as a list. When
  `oldest != newest` (seen once in 7), the revisions in between are not in the event.
  The ingestor stores the endpoints in `reverted_rev_ids`. The labeler (SPEC §6.4) uses the
  MediaWiki API `mw-reverted` tag as the authoritative label.
- A revert is the **later** edit. The edit that was reverted never changes in the stream, so
  "was this edit reverted?" can only be answered by matching later events or by asking the
  API afterwards. That is why the labeler exists.

## Anonymous editors and temporary accounts

enwiki now uses **temporary accounts** instead of IP editing. These users have names like
`~2026-62670-50`, groups `["*", "temp"]`, `is_temp: true` and a real `user_id`. We set
`user_is_anon = is_temp OR user_id missing` (the second case covers any IP edits that
remain).

## Event ids and resume behaviour

- Each SSE message has an `id:` line: a JSON array with one Kafka position per datacenter
  topic, for example:
  `[{"topic":"eqiad.mediawiki.page_change.v1","partition":0,"timestamp":1795952273137},
    {"topic":"codfw.mediawiki.page_change.v1","partition":0,"timestamp":1795952346958}]`
  Entries hold either an `offset` (`-1` means none yet) or a `timestamp` in ms.
- **`Last-Event-ID: <that id>` resumes exactly.** Tested: after reconnecting with the id of
  event N, the next 3 events received were N+1, N+2, N+3 (same `meta.id`), with no gap and
  no duplicate.
- `?since=<ISO-8601 or ms epoch>` starts from a point in time. It is approximate (it started
  ~2 min earlier than asked) and only useful when there is no stored id.
- Retention: `since=2026-10-01` started at **2026-11-17**, so the history window is
  ~12 days. If the ingestor is down for longer, it silently starts at the oldest event
  still kept.
- Treat the id as an **opaque string**. Store it and send it back unchanged.

**Ingestor policy:** store the id of the last event that has been fully handled (either
acknowledged by Redpanda or filtered out). Send it as `Last-Event-ID` on every reconnect and
on restart. With no stored id, start live. Replays after a crash are possible because the
cursor is saved periodically, so delivery is at-least-once and the worker dedupes by
`rev_id` (CLAUDE.md).

## Etiquette and connection behaviour

- Send a descriptive User-Agent with contact details. Clients without one may be blocked.
- The server may close long-lived connections (not seen during the 5-minute probe). A clean
  EOF is treated as normal and we reconnect at once. Errors (HTTP 429/5xx, timeouts) use
  exponential backoff with jitter and honour `Retry-After`.
- One connection per stream is enough. Do not fan out several connections.

## Observed throughput (enwiki, namespace 0, edits only)

| Stream | Window | Events | Rate |
|---|---|---|---|
| recentchange | 120 s | — | 0.75/s |
| revision-create | 120 s | — | 0.77/s |
| page_change.v1 | 120 s | — | 0.75/s |
| page_change.v1 | 300 s | 190 | 0.63/s |

That is roughly **40–45 edits/min, ~60k/day** in a quiet weekend hour. Weekday peaks will
be higher, so plan for ~2/s. The whole global `page_change.v1` stream is ~18 ev/s, which is
the number the ingestor has to parse.
