# Decisions

Updated: 2026-07-26 16:35:00 +07:00.

## Accepted

- BE `URBANAGENT_CODEX_CONTEXT.md` remains the canonical context.
- FE `URBANAGENT_CODEX_CONTEXT.md` is a mirror and is byte-identical after this sync.
- The approved Phase 0 runtime dataset is `data/canonical/urbanagent_poi_master_v1.csv`.
- The canonical CSV and manifest were not modified.
- The dataset decision file was not modified.
- `Global_ID` is the canonical legacy key exposed by compatibility APIs.
- `RestaurantID` is a source identifier, not a verified Google `place_id`.
- `Alias_Global_IDs` preserves merged row IDs and must not create extra product POIs.
- Urban-void rows are excluded from traveler POIs, recommendations, itineraries, maps, and POI counts.
- Missing coordinates, address, admin-boundary, rating, review count, and freshness values must stay unknown/null unless verified.
- Phase 0 may add tests and safety foundation only.
- Phase 1 was explicitly approved, implemented through Batch 3, merged to
  `main`, and tagged `phase-1-batch-3`.
- Phase 2 was explicitly approved on 2026-07-26 for traveler API v2 planning
  and specification.

## New Decisions In This Fix Batch

- Fix BOM at the CSV parser header layer instead of editing the canonical CSV.
- Use Node built-in `node:test` for Phase 0 backend tests, avoiding new dependencies.
- Keep Phase 0 tests under `tests/phase0/`.
- Expose `imageUrls` as the canonical normalized image collection and keep `imageUrl` as a compatibility first-image field.
- Keep frontend app code unchanged in this blocker fix; only sync frontend rules/context.
- Run frontend production build to `C:\tmp\urbanagent-fe-build-phase0-fix` to avoid modifying repo `dist`.
- Leave broad frontend lint debt unresolved and reported, per user instruction.

## Phase 1 Decisions

- Start Phase 1 only after explicit user approval on 2026-07-26.
- Use a modular monolith data foundation instead of introducing microservices.
- Keep CSV as the default runtime repository until a Postgres migration/import is
  explicitly run and verified.
- Add PostgreSQL/PostGIS migration SQL, but do not run migrations in this batch.
- Add `pg` as the backend Postgres driver dependency.
- Preserve legacy API-compatible POI shape through a `PostgresPoiRepository`
  mapper so old endpoints can switch repositories later without response-field
  churn.
- Treat the Phase 0 canonical CSV as a legacy-canonical import source that
  produces Bronze source records, Gold POI entities, external IDs, aliases,
  image records, and review summaries.
- Keep missing freshness, address, rating, review, and admin-boundary values as
  null/unknown in the import plan.
- Do not auto-merge duplicate candidates in this batch.
- Use Docker Compose with `postgis/postgis:16-3.5-alpine` and port `55432` for
  disposable Postgres/PostGIS verification only.
- Require `URBANAGENT_ALLOW_PHASE1_DB_WRITE=true` for migration, rollback, and
  importer write mode.
- Restrict guarded Phase 1 DB writes to disposable localhost `55432` database
  names containing `phase1`, `test`, or `disposable`.
- Keep importer dry-run as the default; real write mode requires `--write`.
- Do not drop PostGIS or pgcrypto in rollback because extensions may be shared
  in non-disposable databases.
- Use `(poi_id, provider, external_id)` as the external ID primary key so
  identical ID values in different namespaces and duplicate row prevention are
  explicit without implying RestaurantID is a Google Place ID.
- Add unique image association indexes to keep second imports idempotent.
- Treat repeated import runs as new `ingestion_runs`; core entity/source/image/
  alias/review counts must remain unchanged.
- Close the Phase 1 Batch 2 security gate by documenting npm CLI audit failure
  and classifying production advisories through the official npm Bulk Advisory
  POST endpoint with gzip fallback decoding.
- Do not change dependencies during audit closure; direct `pg@8.22.0` remains
  accepted for Phase 1 because no production advisory affects the `pg` path.
- After explicit user approval for Phase 1 security remediation, apply targeted
  production dependency remediation instead of `npm audit fix`, broad updates,
  or dependency dedupe.
- Update direct production dependencies `firebase-admin` to `^14.2.0` and
  `multer` to `^2.2.0`.
- Use explicit npm `overrides` for production transitive advisories:
  `body-parser@2.3.0`, `brace-expansion@5.0.8`, `form-data@2.5.6`,
  `protobufjs@7.6.5`, `qs@6.15.3`, and `uuid@11.1.1`.
- Add three narrow integrity overrides, `call-bind-apply-helpers@1.0.2`,
  `get-intrinsic@1.3.0`, and `hasown@2.0.4`, only to make npm's full
  production dependency tree validation reproducible and free of
  `ELSPROBLEMS`.
- Keep `pg@8.22.0` unchanged because no production advisory affects the new
  PostgreSQL path.
- Treat the dependency integrity gate as passed only after
  `npm.cmd ci --ignore-scripts`, `npm.cmd ls --omit=dev --all`,
  `npm.cmd audit --omit=dev`, backend tests, syntax checks, and Firebase
  Admin/Multer smoke all pass.
- Start Phase 1 Batch 3 only after explicit user approval on 2026-07-26.
- Limit Batch 3 to endpoint-level PostgreSQL runtime-switch smoke coverage and
  a local disposable PostGIS runbook.
- Keep `src/server.js` runtime behavior intact for Batch 3; use a child-process
  smoke test instead of refactoring the server export shape.
- Run Batch 3 endpoint smoke only inside the guarded disposable DB integration
  path with `URBANAGENT_PHASE1_INTEGRATION=true`.
- Continue to require `URBANAGENT_POI_REPOSITORY=postgres` for PostgreSQL API
  runtime tests; CSV remains default when the env var is absent.
- Cover existing endpoint compatibility before adding API v2 behavior:
  `/api/eda`, `/api/pois/data-quality`, `/api/agent/recommend-poi`, and
  `/api/agent/create-itinerary`.

## Phase 2 Planning Decisions

- Limit this batch to planning/specification documentation only.
- Phase 2 scope is backend Traveler API v2.
- Do not modify application code, tests, migrations, package files, canonical
  CSV, manifest, context files, AGENTS files, or frontend source in this
  planning batch.
- Treat all new `/api/v2` endpoint definitions as `PROPOSED FOR PHASE 2` until
  a later implementation batch adds and tests them.
- Preserve all legacy endpoints until equivalent v2 endpoints pass tests.
- Keep CSV as default runtime and PostgreSQL as explicit opt-in during Phase 2.
- Do not perform production database migration/import in Phase 2 planning.
- Keep partner/seller/admin product behavior outside Traveler API v2 scope.
- Defer frontend traveler rebuild to Phase 3.
- Defer City Pack automation/second city to Phase 4+.
- Defer monetization and partner product work to later approved phases.
- Use the new Phase 2 planning artifacts as the review basis:
  - `docs/rebuild/PHASE2_TRAVELER_API_V2_SCOPE.md`
  - `docs/rebuild/PHASE2_TRAVELER_API_V2_CONTRACT_DRAFT.md`
  - `docs/rebuild/PHASE2_TRAVELER_API_V2_EVALUATION_PLAN.md`
- API base path is `/api/v2`.
- Trip resource name is `/trips`.
- Standalone `POST /api/v2/recommendations` endpoint is accepted.
- Guest preview is stateless and non-persistent by default.
- Raw internal scoring signals are not public API contract.
- Public recommendations expose `score`, `reason`, `reasonCodes`,
  `warnings`, and POI provenance.
- `cityId` is required for city-scoped endpoints.
- Only `GET /api/v2/cities` is not city-scoped.
- Da Nang is the only supported Phase 2 city.
- Explicit unknown city returns `CITY_NOT_SUPPORTED`; no silent Da Nang
  fallback is allowed for invalid `cityId`.
- Public v2 metadata must not expose local dataset paths, database table names,
  SQL details, `DATABASE_URL`, repository class names, or storage-mode
  dependencies.
- Public contract metadata uses `contractVersion`, not a fake hash. The Phase
  2 draft contract version is `phase2-traveler-api-v2-draft-1`.
- OpenAPI 3.1 is `APPROVED AND REQUIRED` in Phase 2 Batch 1.
- Batch 1 must create a draft OpenAPI artifact covering only approved Batch 1
  endpoints and common schemas.
- `openApiSha256` may be recorded only after the OpenAPI artifact exists and
  the SHA-256 is calculated from that artifact.
- Common v2 response metadata is minimal: every response requires `apiVersion`
  and `requestId`; city-scoped responses also require `cityId`.
- `datasetVersion` appears only where lineage context is relevant.
- `applicationPoiCount`, `qualitySummary`, and `capabilityStatus` primarily
  belong in `GET /api/v2/cities/:cityId/status`.
- Unknown values are represented by `null` and/or explicit status fields, not
  empty strings or zero.
- Route summaries must mark partial/unknown routes with known/unknown leg
  counts and must not imply zero distance/time.
- Rating contract separates normalized scale-5 rating, Google scale-5 source
  rating/count, Foody scale-10 source rating, nullable review count, and sample
  review data.
- Source identifiers are typed objects with namespace/value/source;
  `RestaurantID` is not a Google Place ID.
- Capabilities use states such as `unavailable`, `planned`, `experimental`, or
  `available`; no capability is public `true` before implementation and
  validation.
- Phase 2 core approved scope is limited to cities, city status, POI
  search/detail, recommendations, and stateless trip preview.
- Trip persistence/edit/replan/stop edit/feedback persistence routes are
  `CONDITIONAL - NOT APPROVED FOR IMPLEMENTATION`.
- Request IDs are generated server-side when absent; optional `X-Request-Id`
  requires validation and must be returned in responses/logs without logging
  tokens or sensitive payloads.
- Accepted `X-Request-Id` length is 1 to 128 characters and may contain ASCII
  letters, digits, dot, underscore, colon, and hyphen.
- Missing or invalid `X-Request-Id` generates a new server requestId, does not
  echo the invalid value, continues the request, and must not reject an
  otherwise valid API request.
- Conditional authenticated routes use Firebase Bearer tokens; local dev
  fallback must never work in production and tests must not contact Firebase
  production.
- Batch 1 owns all POI search pagination behavior: limit validation, default
  limit 20, maximum limit 100, opaque cursor, cursor validation, deterministic
  search/list sorting, canonical `Global_ID` final tie-break, `total`,
  `nextCursor`, CSV-default endpoint behavior, and OpenAPI contract.
- Batch 2 owns recommendation v2, recommendation deterministic ranking,
  reasonCodes, recommendation fixture foundation, and quality evaluation
  preparation.
- Legacy versus v2 is used for behavioral parity evaluation, not as separate
  ranking algorithms.
- Recommendation-quality evaluation compares B0 current `recommendPOIs`
  against B1 category-only, B2 rating/popularity, and approved ablations.
- Capability transition rule: planning examples may show `planned`; after an
  endpoint is implemented and validated it may become `experimental` for
  local/test status, and becomes `available` only when approved environment
  criteria pass.

## Phase 2 Batch 1 Implementation Decisions

- Implement only the approved read-only Traveler API v2 foundation endpoints in
  this batch:
  - `GET /api/v2/cities`
  - `GET /api/v2/cities/:cityId/status`
  - `GET /api/v2/pois/search`
  - `GET /api/v2/pois/:poiId`
- Mount the v2 router only in the primary backend runtime `src/server.js`.
- Keep legacy routes unchanged and keep CSV as the default POI runtime.
- Keep PostgreSQL explicit opt-in; do not switch default runtime behavior.
- Use shared Traveler API v2 helpers for response envelopes, request ID
  resolution, pagination, POI search, and POI serialization.
- Accept valid `X-Request-Id` values with ASCII letters, digits, dot,
  underscore, colon, and hyphen, length 1 to 128 characters.
- Replace missing or invalid request IDs with generated server request IDs;
  never echo invalid caller values and do not reject otherwise valid requests
  for tracing-header issues.
- Use `CITY_NOT_SUPPORTED` for unsupported explicit `cityId`; do not silently
  fallback to Da Nang.
- Require `cityId` for all city-scoped v2 endpoints except `GET /api/v2/cities`.
- Implement POI search pagination with default limit `20`, maximum limit `100`,
  opaque base64url cursors, cursor validation, deterministic sorting, and
  canonical `Global_ID` tie-break behavior.
- Expose POI provenance through typed `sourceIdentifiers` and do not expose
  ambiguous legacy `placeId` or raw `sourceIds` in Traveler API v2 POI
  responses.
- Mark implemented Batch 1 capabilities as `experimental`, planned future
  Traveler API v2 capabilities as `planned`, and unavailable external/live or
  persistence capabilities as `unavailable`.
- Create the OpenAPI 3.1 draft artifact at
  `docs/rebuild/PHASE2_TRAVELER_API_V2_OPENAPI_DRAFT.json`.
- Record the real OpenAPI SHA-256 only after generating the artifact:
  `58599da0dd29023c5d25eee1fc74da7f52339d3e131d6d5542344974b6577a9b`.
- Do not implement recommendation v2, itinerary preview v2, persistence,
  edit/replan, feedback persistence, frontend changes, production DB work, or
  Phase 2 Batch 2 in this batch.

## Phase 2 Proposals Pending User Acceptance

- Add versioned backend traveler endpoints under `/api/v2` in separately
  approved implementation batches.
- Add core city/status, POI search/detail, recommendation, and stateless
  itinerary preview endpoints first.
- Keep trip persistence/edit/replan/stop edit/feedback persistence as
  conditional contract drafts only until persistence approval.
- Use a stable v2 response envelope with `ok`, `data` or `error`, and `meta`.
- Return `CITY_NOT_SUPPORTED` for unknown city IDs instead of silently falling
  back to Da Nang.
- Add machine-readable reason/warning codes while preserving display reasons.
- Implement Phase 2 in small batches with legacy compatibility tests after each
  batch.
- Create the required OpenAPI 3.1 specification in Batch 1.

## Still Open

- Decide whether restored root CSV Git LFS pointer files should remain tracked for legacy compatibility in the eventual Phase 0 commit.
- Decide whether `.gitignore` changes from the earlier Phase 0 patch should be kept.
- Decide when to add a real frontend test runner.
- Decide whether Phase 1 should restore road-name density through verified address/admin data or leave route density proximity-only until PostGIS.
- Decide whether conditional trip persistence belongs in Phase 2.
- If persistence is approved, decide whether Firestore remains the persistence
  mechanism.
- Decide whether a Firebase emulator is required for conditional persistence
  tests.
- Decide what process and reviewers will create the curated query fixture.

## Phase 2 Batch 2 Implementation Decisions

- Implement only the approved standalone Traveler API v2 recommendation
  endpoint:
  - `POST /api/v2/recommendations`
- Keep the existing `recommendPOIs` algorithm as B0/current behavior. Batch 2
  wraps it in a public v2 contract and does not claim recommendation-quality
  superiority.
- Require `cityId` in the recommendation request body. Missing `cityId`
  returns `VALIDATION_ERROR`; unsupported explicit `cityId` returns
  `CITY_NOT_SUPPORTED`.
- Keep Da Nang as the only supported Phase 2 city and keep CSV as the default
  runtime.
- Use recommendation limit default `5` and maximum `20` for the v2 endpoint.
- Public recommendation items expose only `poi`, `score`, `reason`,
  `reasonCodes`, `warnings`, and `provenance`.
- Do not expose raw internal scoring signals, `scoreRaw`, ambiguous
  `sourceIds`, or `placeId` in Traveler API v2 recommendation responses.
- Apply deterministic public ordering by score descending, normalized name
  ascending, and canonical `Global_ID` ascending.
- Add a curated smoke/evaluation fixture foundation for `quan cafe yen tinh`.
  The fixture is not a scored relevance benchmark and must not be used for
  quality superiority claims.
- Mark `recommendations` capability as `experimental` after implementation and
  validation. Keep `tripPreview` as `planned`; persistence/edit/replan/feedback
  remain `unavailable`.
- Do not implement itinerary preview v2, trip persistence, frontend changes,
  PostgreSQL default runtime, production database work, Firebase production
  access, Phase 2 Batch 3, or later-phase work in Batch 2.

## Decision - Future Multi-Source POI Architecture

Date: 2026-07-31.

Status: `APPROVED AS DOCUMENTED FUTURE DIRECTION`.

UrbanAgent will retain the current 4166-POI Da Nang canonical dataset as the
fixed Phase 2 runtime and evaluation baseline.

Future data expansion will use a layered architecture:

1. approved persistent open sources,
2. licensed or request-time commercial enrichment,
3. UrbanAgent-owned local enrichment,
4. evidence-backed derived intelligence.

The existing application `Global_ID` remains the legacy canonical POI key.

External identifiers remain namespaced source identifiers and do not create
independent product POIs without entity resolution.

No external source may be ingested without license, storage, display,
redistribution, attribution, deletion, refresh, cost, security, and quality
review.

Competitor products, including Wanderlog, Mindtrip, and Layla, are approved
for benchmarking only and are prohibited as scraped POI sources.

Phase 2 must not:

- change the canonical dataset,
- change the 4166 application POI baseline,
- add a second city,
- introduce a source ingestion pipeline,
- claim global coverage.

Detailed governance:

- `docs/rebuild/MULTI_SOURCE_POI_STRATEGY.md`
- `docs/rebuild/DATA_SOURCE_LICENSE_POLICY.md`

Implementation requires a separate approval:

`APPROVED MULTI-SOURCE POI SPIKE`

Mobile product design remains deferred and is not part of this decision.

## Proposed Decision - Phase 2 Batch 3 Trip Preview Design

Date: 2026-08-01.

Status: `PROPOSED - PENDING USER APPROVAL`.

UrbanAgent proposes Phase 2 Batch 3 as a backend-only, stateless Traveler API
v2 trip preview endpoint:

`POST /api/v2/trips/preview`

Proposed decisions:

- Trip preview is non-persistent.
- Trip preview reuses Phase 2 Batch 2 recommendation scoring as its candidate
  generator.
- Itinerary construction is deterministic.
- Stop durations use the versioned Batch 3 duration policy:
  requested duration, approved POI-specific duration, category default, then
  global fallback.
- Requested `durationMinutes` range is 15 to 480 minutes.
- `maxStopsPerDay` is 1 to 6, with defaults by pace:
  `relaxed=3`, `balanced=4`, `packed=6`.
- `dayCount` is 1 to 7 to keep MVP preview bounded and testable.
- Known travel legs use local haversine estimation only.
- Missing-origin first leg remains unknown:
  `distanceMeters: null`, `travelDurationMinutes: null`,
  `estimationMethod: null`; `calculationSource: "missing-origin"` is allowed
  only as an explanatory field.
- Travel from an unknown origin to the first stop is not included in schedule
  feasibility.
- Opening-hours behavior is conservative: use only approved runtime data,
  otherwise emit deterministic warnings and do not fabricate hours.
- Warnings are machine-readable, deterministic, and traveler-safe.
- `NO_FEASIBLE_ITINERARY` is limited to structurally valid requests with
  impossible hard constraints.
- No persistence, saved trips, itinerary mutation, feedback persistence,
  external routing provider, frontend implementation, mobile implementation,
  second city, or external POI integration is included.

Required implementation approval phrase:

`APPROVED PHASE 2 BATCH 3`

The phrase appearing inside this documentation does not itself grant approval.

At the time of the design approval record, implementation had not started. User approval was later granted and implementation now exists on PR #9 review branch, not merged.

## Approval Event - Phase 2 Batch 3 Trip Preview Design

Date: 2026-08-01.

Status: `IMPLEMENTED_ON_REVIEW_BRANCH_NOT_MERGED`.

User approval phrase:

`APPROVED PHASE 2 BATCH 3`

This approval officializes the documented Phase 2 Batch 3 Trip Preview design
for implementation planning after the documentation is committed, reviewed,
merged, and post-merge validated.

Approved design boundaries:

- backend Traveler API v2 design for `POST /api/v2/trips/preview`,
- non-persistent trip preview,
- Da Nang-only canonical 4166-POI baseline,
- reuse of Batch 2 deterministic recommendations,
- deterministic day allocation and stop ordering,
- versioned duration policy,
- local haversine travel-time estimates,
- conservative opening-hours handling,
- normalized warning severity enum: `info`, `warning`, `error`,
- explicit `FEASIBLE`, `FEASIBLE_WITH_WARNINGS`, `PARTIAL`, and
  `INFEASIBLE` status semantics,
- narrow HTTP 422 `NO_FEASIBLE_ITINERARY` semantics,
- deterministic evaluation gates.

Implementation exists on PR #9 review branch and has not merged. Production/main runtime remains at the merged Phase 2 Batch 2 baseline until PR #9 is merged and post-merge validation passes.

This approval does not authorize:

- external POI ingestion,
- multi-source implementation,
- frontend or mobile implementation,
- production database cutover,
- Firebase production access,
- additional cities,
- trip persistence,
- saved trips,
- trip mutation,
- booking,
- payments.

The following approvals remain not granted:

## Decision - Phase 6 evidence and reliability boundary

Date: 2026-09-04.

Status: IMPLEMENTED_ON_REVIEW_BRANCH_NOT_MERGED.

- Canonical POIs describe stable identity; time-sensitive observations live in
  an independent evidence overlay with explicit TTL and provenance.
- Only fresh verified evidence can support a current-status claim. Conflicts,
  staleness, unknown hours, and unknown accommodation availability remain
  visible.
- Verified traveler arrival/feedback is evidence, not authority to rewrite
  canonical data.
- Business outputs are descriptive decision-support evidence and verification
  checklists, not investment scores or financial advice.
- External providers use bounded reliability controls and are unavailable when
  credentials are absent. No partner capability is simulated.

The pre-existing approval list below remains historical project context:

- `APPROVED MULTI-SOURCE POI SPIKE`
- `APPROVED DATA SOURCE LICENSE POLICY`

## Decision - Trusted read-only Admin authorization boundary

Date: 2026-08-25.

Status: `IMPLEMENTED_ON_REVIEW_BRANCH_NOT_MERGED`.

Decision:

- Use the single Firebase Admin app already owned by the backend.
- Authorize Admin only from a verified Firebase ID token containing the exact
  custom claim `admin: true`.
- Keep traveler development fallback behavior separate from the strict Admin
  verifier; unverified development tokens can never reach Admin handlers.
- Protect the complete `/api/admin/*` namespace centrally with strict
  authentication, `requireAdmin`, and per-identity rate limiting.
- Keep the first Admin backend foundation read-only. Unsupported writes return
  `405 admin_api_read_only`.
- Bootstrap or revoke the claim only through the local operator script; there
  is no public self-elevation endpoint.
- Let the frontend role remain navigation/display state only. The Admin UI is
  mounted only after `/api/admin/me` succeeds.
- Keep global trip reads, analytics, logs, Agent telemetry, user mutation, POI
  mutation, and server configuration unavailable until separately approved.

Non-decisions:

- No production Firebase user or data was changed.
- No custom role hierarchy, public claim-management API, Admin write API,
  deployment, merge, canonical-data change, or Google live activation.

## Decision - Request-time external destinations in trip preview

Date: 2026-08-21.

Status: `IMPLEMENTED_ON_REVIEW_BRANCH_NOT_MERGED`.

Decision:

- Use the public Photon endpoint as the default request-time resolver for the
  explicitly approved product hotfix, while retaining the environment override
  and existing outbound URL guards.
- Accept at most 20 validated temporary places in a trip-preview request. IDs
  must use the `temporary:` namespace, coordinates must be valid and within the
  Da Nang City Pack bounds, and source attribution is preserved.
- Automatically include a supplied temporary place as a hard request
  constraint, while keeping it `canonical=false` through serialization,
  scheduling, save, and replan.
- Prioritize all feasible hard includes before optional recommendations, then
  apply the existing geographic ordering policy.

Non-decisions:

- No canonical creation, ingestion, cache, provider payload persistence,
  production database/Firebase write, second city, or runtime repository
  switch.
- No road provider or routing engine was added; the UI reuses `/api/route`.

## Decision - Harden the disabled Stage 5D.1 geocoder proxy

Date: 2026-08-20.

- Keep destination geocoding disabled until an approved staging endpoint and
  exact hostname are configured server-side.
- Permit only HTTPS providers on the configured hostname allowlist; local HTTP
  remains available only outside production for isolated tests.
- Bound the public request-time proxy to 30 requests per minute per backend
  process by default, configurable up to the hard maximum in middleware.
- Return controlled application errors for timeout, transport, invalid JSON,
  unsupported city, disallowed provider, and rate-limit conditions.
- Do not cache provider responses while source cache approval remains absent.
- Do not expose provider configuration through `VITE_*`, responses, or logs.
- Redact number-bearing search text before optional frontend analytics writes;
  live geocoding still receives the user query only for the requested lookup.
- These safeguards do not approve Photon or any provider for staging/runtime;
  provider onboarding and real acceptance remain separate gates.

## Decision - Phase 2 Feedback Persistence Deferral

Date: 2026-08-09.

Status: `DEFERRED_NOT_IMPLEMENTED_IN_PHASE_2`.

Decision:

Do not implement feedback persistence in Phase 2.

The route:

- `POST /api/v2/trips/:tripId/feedback`

remains a future conditional capability and requires explicit future user
approval before implementation.

Implications:

- Phase 2 final-gate evaluation must not fail solely because feedback
  persistence is absent.
- No fake feedback endpoint may be added to make a checklist pass.
- No production Firebase or database write is allowed for feedback in Phase 2.

## Decision - Phase 2 Final Gate Classification

Date: 2026-08-09.

Status: `PHASE_2_CLOSED`.

Decision:

The final Phase 2 gate may be closed after the missing local disposable
PostgreSQL/PostGIS infrastructure becomes available and the documented
CSV/PostgreSQL parity test passes.

Accepted evidence from this run:

- Canonical CSV integrity passed.
- CSV-default runtime passed.
- Legacy/v2 compatibility passed in CSV mode.
- Performance p50/p95 was recorded without numeric threshold claims.
- Scientific/offline evaluation limitations were documented without quality
  overclaiming.
- Backend tests passed.
- CSV/PostgreSQL parity passed in explicit disposable PostgreSQL mode.

Final classification:

- `PHASE 2 CLOSED`

## Decision - Phase 2 Batch 5 Authenticated Trip Persistence

Date: 2026-08-09.

User approval:

`APPROVED PHASE 2 BATCH 5`

Accepted implementation choices:

- Implement the approved saved-trip API under `/api/v2/trips`.
- Keep `POST /api/v2/trips/preview` stateless and nonpersistent.
- Derive owner identity only from authenticated request context.
- Use existing Firebase Auth plus Firestore infrastructure for production
  saved user trips.
- Use a guarded nonproduction memory adapter for tests/local smoke only.
- Preserve CSV as the default POI runtime and PostgreSQL/PostGIS as explicit
  opt-in.
- Integrate saved trips into the existing `/urban-agent` experience instead
  of adding a second planner.

Explicit non-decisions:

- No collaboration/share links.
- No feedback/rating persistence.
- No booking/payment.
- No external routing provider.
- No external POI source.
- No second city.
- No multi-source ingestion.
- No mobile app.
- No production Firebase data modification during validation.

## Decision - Demo Sprint Backend Per-Day Time Windows

Date: 2026-08-02.

Status: `IMPLEMENTED_ON_DEMO_BRANCH`.

Branch:

- `demo/2026-08-07-per-day-windows`

Decision:

Support per-day local time-window overrides in the stateless Traveler API v2
trip preview endpoint as a narrow backward-compatible demo extension.

Accepted request semantics:

- preserve existing `trip.dailyWindow.start` / `end`,
- also accept `trip.dailyWindow.startTime` / `endTime`,
- add optional `trip.dayWindows[]` with unique `dayNumber` values from 1 to 7,
- each per-day item may use `start` / `end` or `startTime` / `endTime`,
- each per-day item overrides the default `trip.dailyWindow` for that day,
- `dayNumber` must be within `trip.dayCount`,
- response `trip.days[].dailyWindow` exposes the resolved window for each day.

Rationale:

The 2026-08-07 local video demo needs a clear traveler flow where a user
selects a default daily window and optionally customizes individual days. This
extension keeps the preview stateless and avoids production scope expansion.

Explicit non-decisions:

- No saved trips.
- No trip ownership or history.
- No replan or stop mutation route.
- No feedback persistence.
- No Firebase production use.
- No production PostgreSQL cutover.
- No external POI ingestion or routing provider.
- No second city.
- No mobile implementation.
- No Batch 4 work.

## Decision - Integrated Demo Release 2026-08

Date: 2026-08-08.

Status: `IMPLEMENTED_ON_RELEASE_BRANCH_NOT_MERGED`.

Decision:

Build the final local video-ready demo inside the existing main web
application instead of shipping a standalone `/demo` page.

Accepted implementation choices:

- Use `/urban-agent` as the canonical demo route.
- Preserve the existing app shell, login route, role guard, layout,
  navigation, dashboard, Urban Agent page, and Leaflet route modal.
- Add a demo-only local auth session controlled by
  `VITE_DEMO_AUTH_MODE=true`; when disabled, the Firebase auth flow remains
  unchanged.
- Use the approved Traveler API v2 endpoints:
  `POST /api/v2/recommendations` and `POST /api/v2/trips/preview`.
- Use `trip.date` as the trip start date and expose per-day calendar dates
  in `trip.days[]`.
- Preserve backward-compatible `trip.dailyWindow` behavior and optional
  per-day `trip.dayWindows[]` overrides.
- Show preview routes on the existing map modal as illustrative polylines
  only when no road-route geometry is available.
- Apply narrow dependency security updates needed for the release branch:
  backend `brace-expansion` override to `5.0.9`; frontend same-major
  `react-router-dom` update to `7.18.2` and `protobufjs` override to
  `7.6.5`.

Explicit non-decisions:

- No production Firebase writes.
- No production or shared database access.
- No PostgreSQL default-runtime switch.
- No external routing provider.
- No external POI provider or multi-source implementation.
- No second City Pack.
- No standalone primary `/demo` UI.
- No trip persistence, saved-trip v2, edit, replan, stop mutation, feedback
  persistence, mobile work, Batch 4, or Phase 3 work.

## Decision - Phase 2 Batch 3 Targeted Review Corrections

Date: 2026-08-01.

Status: `IMPLEMENTED_ON_REVIEW_BRANCH_NOT_MERGED`.

Decision:

Apply only the targeted corrections required by strict review of PR #9.

Accepted corrections:

- Keep traveler-safe public fields `trip.explanation`, `trip.dataFreshness`,
  and `travelFromPrevious.warnings`, and document them in OpenAPI.
- Remove internal or redundant public fields `trip.recommendationSummary`,
  `stop.durationPolicyCategory`, `stop.recommendation`, and direct
  `travelFromPrevious.legOrder`.
- Keep active Batch 3 v1 `durationSource` values limited to `requested`,
  `category_default`, and `fallback`.
- Reserve `poi_specific` for a future contract version only after an approved
  canonical duration field exists; do not fabricate one.
- Make each trip-preview fixture execution mode explicit as `endpoint` or
  `engine_unit`.
- Execute all 18 fixture cases meaningfully: 16 through the public endpoint
  and 2 through production scheduling modules with controlled in-memory
  candidates.
- Report endpoint and engine-unit denominators separately.

Explicit non-decisions:

- No persistence, saved-trip, edit, replan, stop mutation, or feedback route.
- No frontend or mobile implementation.
- No second city.
- No PostgreSQL default-runtime switch.
- No external POI source, routing provider, live opening-hours provider, or
  multi-source implementation.

## Decision - Guarded request-time destination geocoder

Date: 2026-08-20.

Status: `IMPLEMENTED_DISABLED_BY_DEFAULT`.

Decision:

- Add `GET /api/geocode/search` for normalized place/address suggestions.
- Keep provider activation behind `URBANAGENT_GEOCODER_URL`.
- Return request-time destination records, not canonical POIs.
- Never assign an UrbanAgent `poiId` to a generic address.
- Preserve provider attribution and reject invalid coordinates.

Non-decisions:

- No source is approved for runtime merely by this code existing.
- No canonical ingestion, persistence, provider payload fixture, production
  deployment, database/Firebase write, or default-runtime change.
- No Batch 4 work.

The following approvals remain not granted:

- `APPROVED MULTI-SOURCE POI SPIKE`
- `APPROVED DATA SOURCE LICENSE POLICY`

## Decision - Phase 2 Batch 3 Runtime Implementation Boundary

Date: 2026-08-01.

Status: `IMPLEMENTED_ON_REVIEW_BRANCH_NOT_MERGED`.

Decision:

Implement only the approved stateless Traveler API v2 trip-preview endpoint:

- `POST /api/v2/trips/preview`

Implementation branch:

- `phase2/batch3-traveler-api-v2-trip-preview`

Accepted implementation choices:

- Reuse the Batch 2 recommendation path through a shared candidate helper
  instead of adding a second recommendation scorer.
- Keep the existing v2 `ok/data/meta` envelope and request-ID behavior.
- Keep CSV as the default POI runtime and PostgreSQL/PostGIS explicit opt-in.
- Use deterministic pure modules for validation, duration policy, local
  Haversine travel policy, warning taxonomy, and trip-preview construction.
- Treat the canonical `Opening_Hours_Raw` field conservatively:
  simple same-day `HH:mm - HH:mm` ranges may be parsed; missing hours remain
  unknown; unparseable values do not become verified-open claims.
- Return `NO_FEASIBLE_ITINERARY` only for structurally valid requests with
  impossible hard constraints such as include/exclude overlap.
- Update OpenAPI 3.1 to document the new preview endpoint while continuing to
  exclude persistence, saved-trip, replan, mutation, feedback, frontend,
  mobile, external routing, and external-source routes.

Explicit non-decisions:

- No trip persistence.
- No saved trips.
- No trip edit, replan, or stop mutation.
- No feedback persistence.
- No frontend or mobile implementation.
- No second City Pack.
- No new dependency.
- No production/shared database or Firebase production access.
- No external POI source, external routing provider, live opening-hours
  provider, or traffic provider.
- No multi-source implementation.

The following approvals remain not granted:

- `APPROVED MULTI-SOURCE POI SPIKE`
- `APPROVED DATA SOURCE LICENSE POLICY`


## 2026-11-10 — NaviGo bounded repository maintenance audit

Fresh FE/BE main SHAs verified through GitHub and full clone history. All original
branches and user workspace changes preserved. See docs/maintenance/ for branch
inventory, technology/runtime distinctions, gaps, tests and cleanup manifest.
Restored reviewed OSRM code/tests from 1d35f26; fixed matrix walk/zero longitude;
aligned six City Pack live-baseline expectations with approved Stage4T 4173 POIs.
Canonical bytes/hash, model weights, master context, production configuration and
deploy workflow unchanged. No deployment or remote branch deletion performed.
PRs remain subject to verification/review and production deployment prohibition.

2026-11-18: User explicitly authorized remaining Graph MVP implementation and verified media registry. Bounded one-photo Commons display decision: COMMONS_MEDIA_DECISION.md; no canonical ingestion. Preview selected options on their own map; retain editor until reviewed apply. Feature defaults unchanged; flag-off acceptance documented in GRAPH_MVP_ACCEPTANCE.md.
