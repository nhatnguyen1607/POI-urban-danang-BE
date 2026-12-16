# Test Report

Updated: 2026-07-26 13:28:46 +07:00.

## Backend

Commands run:

```text
npm.cmd test
node --check src\server.js
node --check server.js
node --check src\services\canonicalCsvPoiRepository.js
node --check src\services\poiRepository.js
node --check src\services\poiDataService.js
node --check src\services\poiRetrievalService.js
node --check src\services\itineraryPlannerService.js
node --check src\services\firestorePersistenceService.js
node --check src\services\contextualPoiRecommenderService.js
node --check ES-system\poi_density_engine.js
node --check tests\phase0\phase0CanonicalData.test.js
node -e <provenance diagnostic>
node -e <EDA source-filter diagnostic>
```

Results:

- `npm.cmd test`: PASS.
- Node test runner summary: 10 tests, 10 pass, 0 fail.
- Syntax checks: PASS.
- Provenance diagnostic: `google_maps+foody` preserved.
- EDA source-filter diagnostic: Google `3946`, Foody `225`, All `4166`.

Backend tests now cover:

- approved canonical CSV path, row count, unique `Global_ID`, and SHA-256.
- BOM/header normalization for `Global_ID`.
- full canonical repository load of 4,166 application POIs.
- `cityId` filtering.
- no urban-void rows in runtime POIs.
- no duplicate `Global_ID`.
- no missing/invalid coordinates and no Da Nang-center coordinate fabrication.
- `RestaurantID` preserved as `sourceId`, not exposed as `placeId`.
- alias IDs preserved without creating extra POIs.
- `Image_URL` split into unique ordered `imageUrls` with `imageUrl` as the first valid URL or null.
- missing rating/review count remains null.
- `Foody_Review_Sample_Count` is not converted into total review count.
- invalid rows are rejected instead of filled.
- Firestore POI normalization preserves unknown rating/review semantics.
- Firestore POI normalization preserves merged-source `google_maps+foody` provenance.
- EDA source compatibility includes merged-source POIs in Google and Foody views.
- itinerary first leg keeps unknown origin distance/time as `null` with `distanceKnown: false`, while later legs remain numeric.
- recommendation and itinerary service smokes return canonical POIs.
- legacy root `ES-system/poi_density_engine.js` no longer reads old `data/poi_data_*.csv` files.

## Frontend

Commands run:

```text
npm.cmd run lint
D:\POI-urban-danang-FE\node_modules\.bin\tsc.cmd --noEmit --pretty false --project tsconfig.app.json
D:\POI-urban-danang-FE\node_modules\.bin\vite.cmd build --outDir C:\tmp\urbanagent-fe-build-phase0-fix --emptyOutDir
npm.cmd test
```

Results:

- `npm.cmd run lint`: FAIL, `122 problems (119 errors, 3 warnings)`.
- `tsc --noEmit`: PASS.
- Vite temp build: PASS after sandbox escalation for `C:\tmp` output.
- Vite warning: one JS chunk is `1,368.16 kB`, above the 500 kB warning threshold.
- `npm.cmd test`: FAIL because no frontend `test` script exists.

Frontend lint failure remains intentionally unresolved because this task explicitly said not to fix all existing frontend lint errors.

## Phase 1 Batch 1

Updated: 2026-07-26 10:08:23 +07:00.

Commands run:

```text
npm.cmd install
npm.cmd test
node --check src\infrastructure\db\postgresClient.js
node --check src\modules\cities\cityConfig.js
node --check src\modules\pois\canonicalPoiImportPlan.js
node --check src\modules\pois\postgresPoiRepository.js
node --check scripts\phase1_import_canonical_pois.js
node --check tests\phase1\phase1DataPlatform.test.js
node --check src\services\poiRepository.js
node --check src\server.js
node --check server.js
npm.cmd run phase1:import:canonical
cd D:\POI-urban-danang-FE
npm.cmd run build
```

Results:

- `npm.cmd install`: PASS; added `pg` dependency. NPM audit summary reported `12 vulnerabilities (1 low, 8 moderate, 3 high)`. No audit fix was run.
- `npm.cmd test`: PASS.
- Node test runner summary: 15 tests, 15 pass, 0 fail.
- Syntax checks: PASS.
- Import dry-run: PASS.
- Frontend production build: PASS.
- Vite warning remains: one JS chunk is `1,368.16 kB`.

Phase 1 test coverage added:

- migration defines PostGIS/pgcrypto and required foundation tables.
- migration does not contain `DROP TABLE` or `TRUNCATE`.
- Da Nang City Pack config is explicit and converts to a PostGIS bbox polygon.
- canonical import plan preserves approved dataset hash and plans 4,166 POIs.
- import plan produces source records, external IDs, aliases, images, and review summaries.
- POI entity records preserve null semantics and field provenance.
- Postgres repository mapper preserves the legacy API-compatible POI shape and does not expose `placeId`.

Import dry-run output:

```text
mode: dry-run
cityId: da-nang
source provider: legacy_canonical_csv
source policyClass: legacy-canonical
source path: data/canonical/urbanagent_poi_master_v1.csv
source sha256: 5cc6ba843e6c93cb0b5403a03c5557f06a2e5d34a74340b4d0b4d6262035f7ae
source rows: 4166
applicationPois: 4166
invalidRows: 0
headerMatchesExpected: true
sourceRecords: 4166
externalIds: 8337
aliases: 985
images: 16246
reviewSummaries: 4166
```

Not run:

- No database migration was run.
- No write import was run.
- No production Firebase operation was run.

## Phase 1 Batch 2

Updated: 2026-07-26 12:20:17 +07:00.

Disposable database:

```text
Docker Compose file: docker-compose.phase1.yml
Image: postgis/postgis:16-3.5-alpine
Host port: 55432
Database: disposable local Phase 1 test database
```

Commands run:

```text
docker compose -f docker-compose.phase1.yml up -d
npm.cmd run phase1:db:migrate
npm.cmd run phase1:import:canonical -- --write
npm.cmd run phase1:db:diagnostics
npm.cmd run phase1:import:canonical -- --write
npm.cmd run phase1:db:diagnostics
npm.cmd run phase1:db:rollback
node -e <list Phase 1 tables after rollback>
npm.cmd run phase1:db:migrate
npm.cmd run phase1:import:canonical -- --write
npm.cmd run phase1:db:diagnostics
npm.cmd test
npm.cmd run phase1:import:canonical -- --dry-run
Get-FileHash -Algorithm SHA256 data\canonical\urbanagent_poi_master_v1.csv
node -e <CSV default runtime check>
node --check <Phase 1 scripts, services, and tests>
npm.cmd audit --omit=dev
npm.cmd audit --omit=dev --json
npm.cmd audit --omit=dev --registry=http://registry.npmjs.org
npm.cmd ls pg --omit=dev
npm.cmd ls --omit=dev --depth=0
docker compose -f docker-compose.phase1.yml down -v
```

Results:

- Migration apply: PASS.
- First real write import: PASS.
- First import counts:
  - POI entities: `4166`
  - source records: `4166`
  - external IDs: `8337`
  - aliases: `985`
  - images: `16246`
  - review summaries: `4166`
- Second real write import: PASS.
- Second import core counts: unchanged.
- Idempotency: PASS for core tables; `ingestion_runs` increments by design.
- Rollback: PASS; Phase 1 tables removed.
- Reapply migration and final import: PASS.
- Final diagnostics: PASS.
- PostgresPoiRepository integration: PASS.
- CSV/Postgres selected parity: PASS.
- CSV default runtime: PASS, `CanonicalCsvPoiRepository`, count `4166`.
- Canonical SHA-256: `5cc6ba843e6c93cb0b5403a03c5557f06a2e5d34a74340b4d0b4d6262035f7ae`.
- Container/volume cleanup: PASS.

Final database diagnostics:

```text
cities: 1
poi_entities: 4166
source_records: 4166
external_ids: 8337
aliases: 985
images: 16246
review_summaries: 4166
duplicate source records: 0
duplicate external IDs: 0
duplicate aliases: 0
duplicate image associations: 0
orphan source records/external IDs/aliases/images/reviews: 0
invalid longitude: 0
invalid latitude: 0
null geometry: 0
wrong SRID: 0
coordinate mismatch: 0
outside Da Nang envelope: 0
merged provenance rows: 5
invalid rating ranges: 0
image ordering anomalies: 0
GiST index: poi_entities_location_gix
EXPLAIN observed the GiST index in the representative bbox query.
```

Tests:

```text
Unit/default suite without DB integration:
tests 16
pass 15
fail 0
skipped 1

Full suite with URBANAGENT_PHASE1_INTEGRATION=true:
tests 16
pass 16
fail 0
skipped 0
```

`npm audit --omit=dev`:

- Result: FAIL due npm audit endpoint response parsing failure.
- Error observed: invalid JSON response body from
  `https://registry.npmjs.org/-/npm/v1/security/advisories/bulk`; response
  began with gzip/binary bytes and npm could not parse it as JSON.
- HTTP fallback returned `426 Upgrade Required`.
- No `npm audit fix` or `npm audit fix --force` was run.
- `npm install` previously reported `12 vulnerabilities (1 low, 8 moderate, 3 high)`.
- Direct production dependencies are `cors`, `csv-parser`, `express`,
  `firebase-admin`, `multer`, and `pg`.
- New `pg` direct dependency is installed as `pg@8.22.0`.
- Official npm Bulk Advisory POST with gzip fallback decoding returned a usable
  production-only classification.

## Phase 1 Batch 2 Security Audit Closure

Updated: 2026-07-26 12:31:18 +07:00.

Commands run:

```text
node --version
npm.cmd --version
npm.cmd config get registry
npm.cmd config get userconfig
npm.cmd config get globalconfig
npm.cmd config get proxy
npm.cmd config get https-proxy
npm.cmd ping --registry=https://registry.npmjs.org/
npm.cmd audit --omit=dev --registry=https://registry.npmjs.org/
npm.cmd audit --omit=dev --json --registry=https://registry.npmjs.org/
npm.cmd audit --omit=dev --json --registry=https://registry.npmjs.org/ --userconfig=<empty temp npmrc>
npm.cmd audit --omit=dev --json --registry=https://registry.npmjs.org/ --cache=<temp cache> --prefer-online
wsl.exe sh -lc "npm audit --omit=dev --json --registry=https://registry.npmjs.org/"
npm.cmd config ls -l | rg -n "audit|compress|gzip|encoding|fetch|registry|proxy"
node <temp official npm bulk advisory classifier>
Remove-Item <temp audit artifacts>
```

Environment:

```text
Node: v24.11.1
npm: 11.6.2
registry: https://registry.npmjs.org/
proxy: null
https-proxy: null
npm ping: PASS
```

NPM CLI audit behavior:

```text
npm audit --omit=dev: FAIL
npm audit --omit=dev --json: FAIL
empty userconfig audit: FAIL
isolated cache audit: FAIL
WSL npm audit: FAIL
HTTP registry fallback: FAIL, 426 Upgrade Required
```

Observed failure:

```text
invalid json response body at https://registry.npmjs.org/-/npm/v1/security/advisories/bulk
Unexpected token '\u001f', gzip/binary response was parsed as JSON
```

Production advisory classification source:

```text
Official npm Bulk Advisory POST endpoint
Accept-Encoding: identity
Response was still gzip; decoded locally before JSON parsing
Production dependency tree source: npm ls --omit=dev --all --json
Package/version source: package-lock.json production packages only
```

Production-only summary:

```text
production packages checked: 252
advisory records affecting installed production versions: 9
severity: 1 low, 4 moderate, 4 high
direct advisories: 2
transitive advisories: 7
advisories affecting new pg path: 0
pg version: 8.22.0
```

Production advisories:

```text
body-parser@2.2.2
- severity: low
- range: >=2.0.0 <2.3.0
- path: express@5.2.1 > body-parser@2.2.2
- direct: no
- fix availability from bulk payload: none listed
- remediation character: likely transitive Express/body-parser update when available
- affects pg path: no

brace-expansion@2.1.1
- severity: high
- range: >=2.0.0 <2.1.2
- path: firebase-admin > @google-cloud/firestore > google-gax > rimraf > glob > minimatch > brace-expansion
- direct: no
- fix availability from bulk payload: none listed
- remediation character: transitive Firebase/Google dependency update or override only with approval
- affects pg path: no

brace-expansion@2.1.1
- severity: high
- range: <=5.0.7
- path: same Firebase/Google transitive path
- direct: no
- fix availability from bulk payload: none listed
- remediation character: transitive Firebase/Google dependency update or override only with approval
- affects pg path: no

form-data@2.5.5
- severity: high
- range: <2.5.6
- path: firebase-admin > @google-cloud/storage > retry-request > @types/request > form-data
- direct: no
- fix availability from bulk payload: none listed
- remediation character: transitive Firebase/Google dependency update or override only with approval
- affects pg path: no

multer@2.1.1
- severity: high
- range: >=1.0.0 <2.2.0
- path: multer@2.1.1
- direct: yes
- fix availability from bulk payload: none listed
- remediation character: direct minor/patch update likely needed, but not changed in this task
- affects pg path: no

multer@2.1.1
- severity: moderate
- range: >=2.0.0-alpha.1 <2.2.0
- path: multer@2.1.1
- direct: yes
- fix availability from bulk payload: none listed
- remediation character: direct minor/patch update likely needed, but not changed in this task
- affects pg path: no

protobufjs@7.6.3
- severity: moderate
- range: >=7.5.0 <=7.6.4
- paths: Firebase/Google Firestore/gax/protobufjs transitive paths
- direct: no
- fix availability from bulk payload: none listed
- remediation character: transitive Firebase/Google dependency update or override only with approval
- affects pg path: no

qs@6.15.1
- severity: moderate
- range: >=6.11.1 <=6.15.1
- paths: express@5.2.1 > qs and express > body-parser > qs
- direct: no
- fix availability from bulk payload: none listed
- remediation character: transitive Express/qs update or override only with approval
- affects pg path: no

uuid@9.0.1
- severity: moderate
- range: <11.1.1
- paths: firebase-admin > @google-cloud/storage > gaxios/teeny-request > uuid
- direct: no
- fix availability from bulk payload: none listed
- remediation character: transitive Firebase/Google dependency update or override only with approval
- affects pg path: no
```

Conclusion:

- The new Phase 1 `pg@8.22.0` dependency and its dependency path have no
  production advisories in this classification.
- Existing production advisories are in Express/Multer/Firebase transitive
  surfaces and remain unresolved because this task prohibited dependency changes.
- No package file, lockfile, application code, migration SQL, tests, frontend
  file, production database, or Firebase data was modified during audit closure.

## Phase 1 Security Remediation

Updated: 2026-07-26 12:52:16 +07:00.

Commands run:

```text
npm.cmd view multer version versions --json
npm.cmd view body-parser version versions --json
npm.cmd view qs version versions --json
npm.cmd view protobufjs version versions --json
npm.cmd view form-data version versions --json
npm.cmd view uuid version versions --json
npm.cmd view brace-expansion version versions --json
npm.cmd view firebase-admin version dependencies --json
npm.cmd install --ignore-scripts
npm.cmd ls body-parser brace-expansion form-data multer protobufjs qs uuid pg firebase-admin --omit=dev --all
npm.cmd audit --omit=dev
npm.cmd audit --omit=dev --json
npm.cmd test
node --check src\server.js
node --check server.js
node --check src\infrastructure\db\phase1MigrationRunner.js
node --check src\modules\pois\postgresPoiRepository.js
node --check scripts\phase1_import_canonical_pois.js
node --check tests\phase1\phase1PostgresIntegration.test.js
npm.cmd ls --omit=dev --depth=0
```

Remediation applied:

```text
firebase-admin: ^14.0.0 -> ^14.2.0
multer: ^2.1.1 -> ^2.2.0
override body-parser -> 2.3.0
override brace-expansion -> 5.0.8
override form-data -> 2.5.6
override protobufjs -> 7.6.5
override qs -> 6.15.3
override uuid -> 11.1.1
pg remains 8.22.0
```

Results:

- `npm.cmd audit --omit=dev`: PASS, `found 0 vulnerabilities`.
- `npm.cmd audit --omit=dev --json`: PASS.
  - info: `0`
  - low: `0`
  - moderate: `0`
  - high: `0`
  - critical: `0`
  - total: `0`
  - production dependencies counted by audit metadata: `156`
  - total dependencies counted by audit metadata: `298`
- `npm.cmd test`: PASS.
  - tests: `16`
  - pass: `15`
  - fail: `0`
  - skipped: `1` because the disposable Postgres integration test skips when
    database environment variables are absent.
- Syntax checks: PASS for server entrypoints, Phase 1 migration runner,
  Postgres repository, importer, and Phase 1 integration test.
- `npm.cmd ls --omit=dev --depth=0`: PASS.
  - `cors@2.8.6`
  - `csv-parser@3.2.0`
  - `express@5.2.1`
  - `firebase-admin@14.2.0`
  - `multer@2.2.0`
  - `pg@8.22.0`
- `npm.cmd ls --omit=dev --all`: residual `ELSPROBLEMS` warning from npm's
  override-tree validation under `get-intrinsic` /
  `call-bind-apply-helpers`; no audit advisory remains.

Safety confirmations:

- No `npm audit fix`, `npm audit fix --force`, `npm update`, `npm upgrade`, or
  `npm dedupe` was run.
- No application source code, migration SQL, tests, canonical CSV, manifest,
  frontend file, production database, or Firebase data was modified.
- PostgreSQL remains opt-in and CSV remains the default runtime.
- Phase 1 Batch 3 was not started.

## Phase 1 Final Dependency Integrity Gate

Updated: 2026-07-26 13:08:43 +07:00.

Commands run:

```text
npm.cmd ls --omit=dev --all
npm.cmd explain get-intrinsic
npm.cmd explain call-bind-apply-helpers
npm.cmd explain body-parser
npm.cmd explain qs
npm.cmd explain firebase-admin
npm.cmd explain multer
npm.cmd explain hasown
npm.cmd install --ignore-scripts
npm.cmd ci --ignore-scripts
npm.cmd audit --omit=dev
npm.cmd audit --omit=dev --json
npm.cmd test
node --check src\server.js
node --check server.js
node --check src\config\firebaseAdmin.js
node --check src\infrastructure\db\phase1MigrationRunner.js
node --check src\modules\pois\postgresPoiRepository.js
node --check scripts\phase1_import_canonical_pois.js
node --check tests\phase1\phase1PostgresIntegration.test.js
node -e <firebase-admin and multer compatibility smoke>
```

Integrity correction:

```text
override call-bind-apply-helpers -> 1.0.2
override get-intrinsic -> 1.3.0
override hasown -> 2.0.4
```

Results:

- Initial `npm.cmd ls --omit=dev --all`: FAIL, exit code `1`.
  - First invalid paths: `get-intrinsic@1.3.0` and
    `call-bind-apply-helpers@1.0.2` under the `qs` / `side-channel` tree.
  - After adding those two overrides, the remaining invalid path was
    `hasown@2.0.4` under `form-data@2.5.6` / `es-set-tostringtag@2.1.0`.
- Final `npm.cmd ls --omit=dev --all`: PASS, exit code `0`; no
  `ELSPROBLEMS`.
- `npm.cmd ci --ignore-scripts`: PASS; clean install from `package-lock.json`
  is reproducible.
- `npm.cmd audit --omit=dev`: PASS, `found 0 vulnerabilities`.
- `npm.cmd audit --omit=dev --json`: PASS.
  - info: `0`
  - low: `0`
  - moderate: `0`
  - high: `0`
  - critical: `0`
  - total: `0`
  - production dependencies counted by audit metadata: `156`
  - total dependencies counted by audit metadata: `298`
- `npm.cmd test`: PASS.
  - tests: `16`
  - pass: `15`
  - fail: `0`
  - skipped: `1` because the disposable Postgres integration test skips when
    database environment variables are absent.
- Syntax checks: PASS for server entrypoints, Firebase Admin config, Phase 1
  migration runner, Postgres repository, importer, and Phase 1 integration
  test.
- Firebase Admin compatibility smoke: PASS for `require('firebase-admin')`,
  `require('firebase-admin/auth')`, and `require('firebase-admin/firestore')`
  entrypoints used by UrbanAgent. The smoke did not initialize Firebase and did
  not connect to production.
- Multer compatibility smoke: PASS for `multer(...).single('image')`, matching
  UrbanAgent upload middleware usage.

Safety confirmations:

- No `npm audit fix`, `npm audit fix --force`, `npm update`, `npm upgrade`, or
  `npm dedupe` was run.
- No application source code, migration SQL, tests, canonical CSV, manifest,
  frontend file, production database, or Firebase data was modified.
- PostgreSQL remains opt-in and CSV remains the default runtime.
- Draft PR #2 remains unmerged and Batch 3 was not started.

## Phase 1 Draft PR Final Readiness Gate

Updated: 2026-07-26 13:28:46 +07:00.

Package placement:

- `call-bind-apply-helpers@1.0.2`, `get-intrinsic@1.3.0`, and
  `hasown@2.0.4` are under `overrides`.
- They are not top-level production dependencies.
- Top-level production dependencies remain `cors`, `csv-parser`, `express`,
  `firebase-admin`, `multer`, and `pg`.
- `devDependencies` is empty.
- Package-lock paths resolve the three integrity overrides under
  `node_modules/call-bind-apply-helpers`, `node_modules/get-intrinsic`, and
  `node_modules/hasown`.

Clean clone:

```text
path: C:\tmp\urbanagent-phase1-readiness-clone
branch: phase1/data-platform-foundation
HEAD: c160f61edc45cbde5da772f1c9f564336b4de41c
git lfs pull: PASS
npm.cmd ci: PASS
git status after npm ci and checks: clean
package.json/package-lock diff after npm ci: none
```

Clean-clone commands and results:

```text
npm.cmd ci
  PASS, added 298 packages and audited 299 packages.
  No lifecycle script failed.
  No credentials were required.

npm.cmd ls --omit=dev --all
  PASS, exit code 0, no ELSPROBLEMS.

npm.cmd audit --omit=dev
  PASS, found 0 vulnerabilities.

npm.cmd audit --omit=dev --json
  PASS, total vulnerabilities 0.

npm.cmd test
  PASS, tests 16, pass 15, fail 0, skipped 1.
  The single skipped test is the disposable Postgres integration test because
  the clean clone did not enable the DB integration environment.
```

Full disposable PostGIS integration:

```text
image: postgis/postgis:16-3.5-alpine
compose file: docker-compose.phase1.yml
host port: 55432
database: urbanagent_phase1_test
container: urbanagent-phase1-postgis

wsl.exe docker compose -f docker-compose.phase1.yml up -d
  PASS

healthcheck
  PASS, healthy

URBANAGENT_PHASE1_INTEGRATION=true npm.cmd test
  PASS, tests 16, pass 16, fail 0, skipped 0.

npm.cmd run phase1:db:diagnostics
  PASS

wsl.exe docker compose -f docker-compose.phase1.yml down -v
  PASS

container cleanup check
  PASS, no urbanagent-phase1-postgis container remains.

volume cleanup check
  PASS, no urbanagent_phase1_postgis_data volume remains.
```

Final DB diagnostics:

```text
poi_entities: 4166
source_records: 4166
external_ids: 8337
aliases: 985
images: 16246
review_summaries: 4166
duplicate checks: 0
orphan checks: 0
invalid longitude: 0
invalid latitude: 0
null geometry: 0
wrong SRID: 0
coordinate mismatch: 0
outside Da Nang envelope: 0
GiST index: poi_entities_location_gix
```

Canonical data:

```text
SHA-256: 5cc6ba843e6c93cb0b5403a03c5557f06a2e5d34a74340b4d0b4d6262035f7ae
runtime count: 4166
CSV default runtime count without URBANAGENT_POI_REPOSITORY: 4166
```

PR file hygiene:

- `git --no-pager diff --name-status main...HEAD`: reviewed.
- `git --no-pager diff --stat main...HEAD`: reviewed.
- `git --no-pager log --oneline --decorate main..HEAD`: reviewed.
- No `.env`, Firebase credential JSON, database dump, diagnostic bundle, raw
  audit output, `node_modules`, `dist`, temporary workspace file, accidental
  `status` file, or full patch artifact was found in the PR diff.
- `package.json` and `package-lock.json` changes are limited to approved
  Phase 1 `pg` dependency, approved security remediation, and final dependency
  integrity overrides.

Safety confirmations:

- No application source, migration SQL, tests, canonical CSV, manifest,
  frontend code, production/shared database, or Firebase production data was
  modified during this final gate.
- No `npm audit fix`, `npm audit fix --force`, `npm update`, `npm upgrade`, or
  `npm dedupe` was run.
- PostgreSQL remains explicit opt-in and CSV remains the default runtime.
- Branch is synchronized with `origin/phase1/data-platform-foundation`.
- Git state confirms Phase 1 `HEAD` is not in `origin/main`; PR #2 was not
  merged in this gate.
- Batch 3 was not started.

Final readiness verdict:

`READY FOR REVIEW`

## Phase 1 Batch 3 Endpoint Runtime Switch

Updated: 2026-07-26 14:26:14 +07:00.

Commands run:

```text
node --check tests\phase1\phase1PostgresIntegration.test.js
npm.cmd test
wsl.exe docker compose -f docker-compose.phase1.yml up -d
docker healthcheck wait for urbanagent-phase1-postgis
URBANAGENT_PHASE1_INTEGRATION=true npm.cmd test
npm.cmd run phase1:db:diagnostics
wsl.exe docker compose -f docker-compose.phase1.yml down -v
wsl.exe docker ps -a --filter name=urbanagent-phase1-postgis
wsl.exe docker volume ls --filter name=urbanagent_phase1_postgis_data
Get-FileHash -Algorithm SHA256 data\canonical\urbanagent_poi_master_v1.csv
node -e <canonical repository count>
node -e <CSV default runtime check>
```

Results:

- Phase 1 integration test syntax: PASS.
- Default `npm.cmd test`: PASS, 16 tests total, 15 passed, 0 failed, 1 skipped.
- Disposable PostGIS healthcheck: PASS, `healthy`.
- Full disposable DB `npm.cmd test`: PASS, 16 tests total, 16 passed, 0 failed, 0 skipped.
- Batch 3 endpoint smoke under `URBANAGENT_POI_REPOSITORY=postgres`: PASS.
- `npm.cmd run phase1:db:diagnostics`: PASS.
- Canonical SHA-256: PASS,
  `5cc6ba843e6c93cb0b5403a03c5557f06a2e5d34a74340b4d0b4d6262035f7ae`.
- CSV default runtime: PASS, repository `csv-default`, count `4166`.
- Disposable container and volume cleanup: PASS.

Endpoint smoke coverage:

```text
GET /api/eda?source=google_maps
  PASS, metrics.totalPOIs 3946, quality applicationPois 4166

GET /api/eda?source=foody
  PASS, metrics.totalPOIs 225

GET /api/pois/data-quality
  PASS, applicationPois 4166, headerMatchesExpected true

POST /api/agent/recommend-poi
  PASS, nonempty results, cityId da-nang

POST /api/agent/create-itinerary
  PASS, nonempty itinerary, cityId da-nang
  missing-origin first leg: distanceKm null, distanceKnown false
```

Final diagnostics:

```text
cities: 1
poi_entities: 4166
source_records: 4166
external_ids: 8337
aliases: 985
images: 16246
review_summaries: 4166
duplicate checks: 0
orphan checks: 0
invalid longitude: 0
invalid latitude: 0
null geometry: 0
wrong SRID: 0
coordinate mismatch: 0
outside Da Nang envelope: 0
merged provenance rows: 5
GiST index: poi_entities_location_gix
```

Safety confirmations:

- CSV remains the default runtime unless `URBANAGENT_POI_REPOSITORY=postgres`
  is set explicitly.
- No production or shared PostgreSQL database was used.
- No Firebase production data was touched.
- The canonical CSV bytes were not modified.
- Phase 2 was not started.

## Phase 2 Batch 1 Traveler API v2 Foundation

Updated: 2026-07-26 22:04:35 +07:00.

Scope validated:

- Traveler API v2 router mounted at `/api/v2`.
- City metadata/status endpoints.
- POI search/detail endpoints.
- Common success/error envelope.
- Request ID handling.
- POI search pagination and deterministic ordering.
- OpenAPI 3.1 Batch 1 artifact.
- CSV default runtime behavior.

Commands run:

```text
node --check src\modules\travelerApiV2\constants.js
node --check src\modules\travelerApiV2\requestContext.js
node --check src\modules\travelerApiV2\pagination.js
node --check src\modules\travelerApiV2\serializers.js
node --check src\modules\travelerApiV2\poiSearch.js
node --check src\modules\travelerApiV2\router.js
node --check tests\phase2\phase2TravelerApiV2Batch1.test.js
node -e <OpenAPI JSON parse>
node -e <OpenAPI SHA-256>
npm.cmd test
```

Results:

- Syntax checks: PASS.
- OpenAPI JSON parse: PASS.
- OpenAPI SHA-256:
  `58599da0dd29023c5d25eee1fc74da7f52339d3e131d6d5542344974b6577a9b`.
- `npm.cmd test`: PASS.
- Test totals: 22 tests, 21 passed, 0 failed, 1 skipped.
- Skipped test: existing Phase 1 disposable PostGIS integration test because
  `URBANAGENT_PHASE1_INTEGRATION=true` was not set.

Endpoint smoke results from `tests/phase2/phase2TravelerApiV2Batch1.test.js`:

```text
GET /api/v2/cities
  PASS, one supported city: da-nang
  valid X-Request-Id echoed
  invalid X-Request-Id replaced by generated requestId

GET /api/v2/cities/da-nang/status
  PASS, applicationPoiCount 4166
  contractVersion phase2-traveler-api-v2-draft-1

GET /api/v2/cities/hue/status
  PASS, HTTP 422 CITY_NOT_SUPPORTED

GET /api/v2/pois/search?source=all without cityId
  PASS, HTTP 400 VALIDATION_ERROR

GET /api/v2/pois/search?cityId=da-nang&limit=101
  PASS, HTTP 400 VALIDATION_ERROR

GET /api/v2/pois/search?cityId=da-nang&source=google_maps&limit=1
  PASS, page.total 3946

GET /api/v2/pois/search?cityId=da-nang&source=foody&limit=1
  PASS, page.total 225

GET /api/v2/pois/search?cityId=da-nang&source=all&limit=1
  PASS, page.total 4166

GET /api/v2/pois/:poiId?cityId=da-nang
  PASS, traveler-safe POI detail shape

GET /api/v2/pois/not-a-real-poi?cityId=da-nang
  PASS, HTTP 404 NOT_FOUND
```

Safety confirmations:

- CSV remains the default runtime.
- PostgreSQL remains explicit opt-in.
- No recommendation v2 endpoint was implemented.
- No itinerary preview v2 endpoint was implemented.
- No trip persistence/edit/replan/feedback endpoint was implemented.
- No frontend source was changed.
- No production database or Firebase production data was touched.
- Canonical CSV bytes were not modified.
- Phase 2 Batch 2 was not started.

## Phase 2 Batch 2 Traveler API v2 Recommendations

Updated: 2026-07-31 19:55:42 +07:00.

Scope validated:

- Standalone `POST /api/v2/recommendations`.
- Request body validation for `cityId`, `query`, `context.location`, and
  recommendation `limit`.
- Public recommendation response fields: `poi`, `score`, `reason`,
  `reasonCodes`, `warnings`, and `provenance`.
- Deterministic recommendation ordering by score, normalized name, and
  canonical `Global_ID`.
- Recommendation smoke/evaluation fixture foundation.
- OpenAPI 3.1 artifact updated for Batch 1 + Batch 2 implemented core
  endpoints only.

Commands run:

```text
node --check src\modules\travelerApiV2\constants.js
node --check src\modules\travelerApiV2\recommendations.js
node --check src\modules\travelerApiV2\router.js
node --check tests\phase2\phase2TravelerApiV2Batch1.test.js
node --check tests\phase2\phase2TravelerApiV2Batch2.test.js
node -e <OpenAPI JSON parse and path list>
npm.cmd test
Get-FileHash -Algorithm SHA256 docs\rebuild\PHASE2_TRAVELER_API_V2_OPENAPI_DRAFT.json
Get-FileHash -Algorithm SHA256 data\canonical\urbanagent_poi_master_v1.csv
node -e <CSV default runtime and count diagnostic>
```

Results:

- Syntax checks: PASS.
- OpenAPI JSON parse: PASS.
- OpenAPI implemented core paths:
  - `/api/v2/cities`
  - `/api/v2/cities/{cityId}/status`
  - `/api/v2/pois/search`
  - `/api/v2/pois/{poiId}`
  - `/api/v2/recommendations`
- OpenAPI SHA-256:
  `371e5de7db74b3fdeaf52999e2f417db0078309edb9ff5fe399dfec210c60da9`.
- Canonical CSV SHA-256: PASS,
  `5cc6ba843e6c93cb0b5403a03c5557f06a2e5d34a74340b4d0b4d6262035f7ae`.
- CSV default runtime: PASS, repository `csv-default`, count `4166`.
- `npm.cmd test`: PASS.
- Test totals: 28 tests, 27 passed, 0 failed, 1 skipped.
- Skipped test remains the existing guarded Phase 1 disposable PostGIS
  integration test when DB integration env vars are absent.

Recommendation v2 smoke results:

```text
POST /api/v2/recommendations
  PASS, nonempty results for query "quan cafe yen tinh"
  cityId da-nang
  limit 5
  deterministic repeated response IDs PASS
  public fields include score, reason, reasonCodes, warnings, provenance
  raw fields absent: signals, scoreRaw, sourceIds, placeId
```

Validation/error results:

```text
missing cityId -> 400 VALIDATION_ERROR
unsupported cityId hue -> 422 CITY_NOT_SUPPORTED
missing/blank query -> 400 VALIDATION_ERROR
invalid recommendation limit -> 400 VALIDATION_ERROR
invalid context.location latitude/longitude rejected by unit validation
```

Safety confirmations:

- CSV remains the default runtime.
- PostgreSQL remains explicit opt-in.
- No production/shared database was used.
- No Firebase production data was touched.
- Canonical CSV bytes were not modified.
- No frontend files were changed.
- No itinerary preview v2, trip persistence/edit/replan, feedback persistence,
  Phase 2 Batch 3, or later-phase work was started.

## Phase 2 Batch 3 - Targeted Fix Validation for PR #9

Date: 2026-08-01.

Branch:

`phase2/batch3-traveler-api-v2-trip-preview`

Implementation clone:

`C:\tmp\urbanagent-phase2-batch3-implementation-20260801-164730`

Status:

`IMPLEMENTED ON REVIEW BRANCH - NOT MERGED`

Scope validated:

- `POST /api/v2/trips/preview`.
- Stateless non-persistent preview only.
- Batch 2 recommendation candidate helper reuse.
- Deterministic validation, stop selection, day assignment, geographic
  ordering, duration policy, local Haversine travel estimates, warnings,
  unscheduled explanations, and feasibility statuses.
- Missing-origin first leg remains unknown/null and does not fabricate
  distance, travel time, or coordinates.
- OpenAPI 3.1 artifact updated for the Batch 3 preview endpoint.
- Public runtime fields and OpenAPI schema now match exactly for trip, stop,
  and travel-leg objects.
- No persistence, replan, mutation, feedback, frontend, mobile, second-city,
  external routing, or external-source route.

Commands run:

```text
npm.cmd ci
npm.cmd ls --omit=dev --all
npm.cmd audit --omit=dev
npm.cmd audit --omit=dev --json
node --check src/server.js and all Traveler API v2 / Phase 2 test JavaScript files
node --test tests/phase2/phase2TravelerApiV2Batch3.test.js
npm.cmd test
node -e <CSV-default endpoint and engine-unit smoke script>
```

Results:

- `npm.cmd ci`: PASS, package files unchanged, 0 vulnerabilities reported by
  install summary.
- `npm.cmd ls --omit=dev --all`: PASS, no ELSPROBLEMS.
- `npm.cmd audit --omit=dev`: PASS, found 0 vulnerabilities.
- `npm.cmd audit --omit=dev --json`: PASS, total production
  vulnerabilities `0`.
- JavaScript syntax checks: PASS, `16` files checked.
- Batch 3 focused tests: PASS, `10` tests, `10` passed, `0` failed,
  `0` skipped.
- Full default test suite: PASS, `38` tests total, `37` passed, `0` failed,
  `1` skipped.
- Allowed skip: existing guarded Phase 1 disposable PostGIS integration test
  when disposable DB variables are absent.
- OpenAPI JSON parse: PASS, OpenAPI version `3.1.0`.
- OpenAPI SHA-256:
  `0cf59e434e270cee80154ac20cf4c32b14c4147b6f8d174364ea93caae326034`.
  This is the SHA-256 of the repository-controlled LF checkout bytes for
  `docs/rebuild/PHASE2_TRAVELER_API_V2_OPENAPI_DRAFT.json`.
- Canonical CSV SHA-256:
  `5cc6ba843e6c93cb0b5403a03c5557f06a2e5d34a74340b4d0b4d6262035f7ae`.
- Canonical application POI count: `4166`.
- CSV default runtime repository: `CanonicalCsvPoiRepository`.
- PostgreSQL/PostGIS remains explicit opt-in.

Public field reconciliation:

```text
trip.explanation: retained and documented in OpenAPI.
trip.dataFreshness: retained and documented in OpenAPI.
trip.recommendationSummary: removed from public runtime and OpenAPI.
stop.durationPolicyCategory: removed from public runtime and OpenAPI.
stop.recommendation: removed from public runtime and OpenAPI.
travelFromPrevious.legOrder: removed from public runtime and OpenAPI.
travelFromPrevious.warnings: retained and documented in OpenAPI.
```

Duration source contract:

```text
durationSource enum: requested, category_default, fallback
durationPolicyVersion: phase2-batch3-duration-v1
poi_specific: removed from active Batch 3 v1 contract; reserved for a future
contract version only after an approved canonical duration field exists.
```

Fixture coverage:

- Path: `tests/fixtures/phase2/tripPreviewQueries.json`.
- Fixture version: `phase2-trip-preview-smoke-v1`.
- Total cases: `18`.
- Endpoint cases: `16`.
- Engine-unit synthetic cases: `2`.
- Execution coverage: `18/18` cases executed with meaningful assertions.
- Endpoint smoke: PASS, `16/16`.
- Engine-unit synthetic execution: PASS, `2/2`.
- Fixture purpose: deterministic software behavior validation, not travel
  quality or scientific superiority proof.

Evaluation metrics:

```text
deterministic replay rate: 15/15
exclusion violation rate: 0/1 violations
duplicate-stop rate: 0/15 duplicates
hard-constraint satisfaction rate on satisfiable cases: 15/15
must-include scheduling rate on satisfiable cases: 4/4
daily-window overflow rate: 0/4 overflows
known opening-hours conflict rate: 3/3 detected
unscheduled explanation coverage: 14/14
warning-code correctness: 16/16
geographic compactness proxy: 15/15 within <= 80 km or unknown route
```

Standalone smoke details:

```text
missing origin: PASS, distanceMeters null, travelDurationMinutes null,
  distanceKnown false, calculationSource missing-origin
explicit origin: PASS, first leg distance/time known
partial preview: PASS
impossible hard constraints: PASS, NO_FEASIBLE_ITINERARY
excluded POI: PASS
must-include POI: PASS
repeated deterministic request: PASS
valid X-Request-Id echo: PASS
invalid X-Request-Id safe regeneration: PASS
forbidden persistence route: PASS
forbidden replan route: PASS
```

Limitations:

- These tests are deterministic software and contract smokes.
- They are not a scientific travel-quality benchmark.
- Local travel estimates use Haversine approximation, not road-network routing
  or live traffic.
- Opening-hours handling remains conservative and uses only approved canonical
  data when present.
- PR #9 remains unmerged; production/main remains at the merged Phase 2
  Batch 2 runtime until PR #9 is reviewed, merged, and post-merge validated.

Safety confirmations:

- Canonical CSV bytes were not modified.
- CSV remains the default runtime.
- PostgreSQL remains explicit opt-in.
- No production/shared database was used.
- No Firebase production data was touched.
- No external POI source or routing provider was queried.
- No frontend or mobile files were changed.
- No persistence, saved-trip, replan, mutation, feedback, second-city,
  multi-source, Batch 4, Phase 3, or later-phase work was started.

## Demo Sprint - Backend Per-Day Time Window Validation

Date: 2026-08-02.

Branch:

`demo/2026-08-07-per-day-windows`

Scope:

- Backward-compatible request parsing for `trip.dailyWindow.startTime` /
  `endTime` aliases.
- Optional `trip.dayWindows[]` per-day local time-window overrides.
- Scheduler uses a per-day override before falling back to `trip.dailyWindow`
  and then `trip.startTime`.
- Response remains stateless and grouped by day through `trip.days[]`.

Commands:

```text
node --check src/modules/travelerApiV2/tripPreviewValidation.js
node --check src/modules/travelerApiV2/tripPreview.js
node --check tests/phase2/phase2TravelerApiV2Batch3.test.js
node -e <OpenAPI JSON parse>
node --test tests/phase2/phase2TravelerApiV2Batch3.test.js
npm.cmd test
npm.cmd audit --omit=dev
npm.cmd ls --omit=dev --all
node -e <per-day-window HTTP smoke>
```

Results:

- JavaScript syntax checks: PASS.
- OpenAPI JSON parse: PASS.
- Batch 3 focused tests: PASS, `12` total, `12` passed, `0` failed.
- Full default test suite: PASS, `40` total, `39` passed, `0` failed,
  `1` guarded optional PostGIS skip.
- `npm.cmd audit --omit=dev`: PASS, `0` vulnerabilities.
- `npm.cmd ls --omit=dev --all`: PASS, no ELSPROBLEMS.
- OpenAPI SHA-256:
  `5dc88bb27797626e4564c6b324e19ed286ae1239bd03eda8d9c736a3aa892988`.
- Canonical CSV SHA-256:
  `5cc6ba843e6c93cb0b5403a03c5557f06a2e5d34a74340b4d0b4d6262035f7ae`.
- Canonical application POI count remains `4166`.

Per-day-window HTTP smoke:

```text
POST /api/v2/trips/preview: 200
stopCount: 5
requestId: demo_sprint:per-day-windows
day 1 dailyWindow: 09:00-17:00
day 2 dailyWindow: 11:00-14:00
day 3 dailyWindow: 08:30-12:30
persisted: false
tripId: null
```

Safety confirmations:

- Canonical CSV bytes were not modified.
- CSV remains the default runtime.
- PostgreSQL/PostGIS remains explicit opt-in.
- No dependency was added or upgraded.
- No production/shared database was used.
- No Firebase production data was touched.
- No external POI source, routing provider, traffic provider, or live
  opening-hours provider was queried.
- No persistence, authentication, trip ownership/history, replan, stop
  mutation, feedback persistence, second-city, mobile, multi-source, Batch 4,
  or frontend implementation was started in this backend Part B patch.

## Integrated Demo Release Validation - 2026-08-08

Branch:

`release/integrated-demo-2026-08`

Clean clones:

- Backend: `C:\tmp\urbanagent-integrated-backend-20260808-175300`
- Frontend: `C:\tmp\urbanagent-integrated-frontend-20260808-175300`

Backend commands and results:

```text
git lfs pull --include="data/canonical/urbanagent_poi_master_v1.csv": PASS
npm.cmd ci: PASS
node --check src\modules\travelerApiV2\tripPreview.js: PASS
node --check src\modules\travelerApiV2\tripPreviewValidation.js: PASS
npm.cmd audit --omit=dev: PASS, 0 vulnerabilities
npm.cmd ls --omit=dev --all: PASS, no ELSPROBLEMS
npm.cmd test: PASS, 40 total, 39 passed, 0 failed, 1 guarded optional PostGIS skip
```

Backend dependency note:

- A new `brace-expansion` production advisory was found for `5.0.8`.
- The release branch applies a narrow override update to `5.0.9`.
- No `npm audit fix` was run.

Canonical data:

```text
data/canonical/urbanagent_poi_master_v1.csv SHA-256:
5cc6ba843e6c93cb0b5403a03c5557f06a2e5d34a74340b4d0b4d6262035f7ae
```

Frontend commands and results:

```text
npm.cmd ci: PASS
npm.cmd audit --omit=dev: PASS, 0 vulnerabilities
npm.cmd run build: PASS
npx.cmd eslint <changed frontend files>: FAIL
```

Frontend dependency note:

- `react-router-dom` was updated within major version from `^7.14.2` to
  `^7.18.2`.
- `protobufjs` is pinned through an override to `7.6.5`.
- Production audit is clean.
- The full dev install still reports dev-only vulnerabilities after `npm ci`;
  these are outside the production audit gate and no `npm audit fix` was run.

Frontend lint note:

- Scoped ESLint reports pre-existing lint debt in existing large files,
  including `no-explicit-any`, `set-state-in-effect`, and purity findings.
- TypeScript production build passes.

Functional coverage added:

- Demo-only local auth path gated by `VITE_DEMO_AUTH_MODE=true`.
- Existing `/urban-agent` route now exposes v2 recommendation and trip preview
  controls.
- Trip start date, 1-7 day selection, default daily windows, and per-day
  window overrides are available.
- Preview stops are grouped by actual calendar day.
- Existing Leaflet route modal can display per-day preview stops with an
  illustrative polyline and explicit non-road-routing label.

Local demo script validation:

```text
C:\Users\ADMIN\UrbanAgent-demo-20260807\start-demo.ps1: PASS
C:\Users\ADMIN\UrbanAgent-demo-20260807\check-demo.ps1: PASS
C:\Users\ADMIN\UrbanAgent-demo-20260807\stop-demo.ps1: PASS
backendReachable: true
frontendRootReachable: true
loginReachable: true
recommendationCount: 3
tripPreview.stops: 5
tripPreview.status: PARTIAL
tripPreview.day1Date: 2026-08-10
tripPreview.day2Date: 2026-08-11
tripPreview.day2Window: 08:00-16:00
tripPreview.day2EndsBy1600: true
tripPreview.persisted: false
tripPreview.tripId: null
deterministic: true
externalProviderUsed: false
productionConfigActive: false
post-cleanup demo processes: none detected
```

## 2026-08-09 - Phase 2 Batch 5 Authenticated Trip Persistence

Commands:

```text
npm.cmd test
npm.cmd run build
npx.cmd eslint src\utils\apiClient.ts
local backend/frontend HTTP smoke with URBANAGENT_SAVED_TRIPS_STORE=memory
```

Results:

```text
Backend tests: PASS, 40 passed, 0 failed, 1 guarded PostGIS skip
Frontend build: PASS
Frontend scoped lint: PASS
Integrated smoke: PASS
```

Covered:

- unauthenticated saved-trip requests rejected,
- create/list/get/update/delete own trip,
- another user cannot get/update/delete the trip,
- trip preview remains nonpersistent,
- recommendations and trip preview remain usable,
- `/urban-agent` save/list/open/update/delete workflow wired to v2 API.

Not covered:

- No production Firebase/Firestore write was performed.
- Browser automation was not available in the clean clone; integrated smoke
  used background backend/frontend servers and HTTP checks.

## 2026-08-09 - Phase 2 Final Gate

Clean backend clone:

`C:\tmp\urbanagent-phase2-final-be-20260809-144128`

Branch:

`phase2/final-gates`

Commands and results:

```text
npm.cmd ci: PASS, 0 vulnerabilities
node --check scripts\phase2_final_gate_evaluation.js: PASS
node scripts\phase2_final_gate_evaluation.js: PASS
npm.cmd test: PASS, 42 total, 41 passed, 0 failed, 1 guarded optional PostGIS skip
npm.cmd audit --omit=dev: PASS, 0 vulnerabilities
docker compose -f docker-compose.phase1.yml up -d: initially blocked while Docker daemon was stopped; PASS after Docker Desktop daemon started
node --test tests\phase1\phase1PostgresIntegration.test.js with URBANAGENT_PHASE1_INTEGRATION=true and URBANAGENT_ALLOW_PHASE1_DB_WRITE=true: PASS, 1 total, 1 passed, 0 failed, 0 skipped
docker compose -f docker-compose.phase1.yml down -v: PASS
npm.cmd test after final-gate documentation update: PASS, 42 total, 41 passed, 0 failed, 1 guarded optional PostGIS skip
```

Final-gate smoke results:

```text
canonical application POIs: 4166
canonical SHA-256: 5cc6ba843e6c93cb0b5403a03c5557f06a2e5d34a74340b4d0b4d6262035f7ae
CSV default runtime: PASS
PostgreSQL opt-in remains explicit: PASS
legacy/v2 Google count: 3946
legacy/v2 Foody count: 225
legacy/v2 All count: 4166
recommendation count: 5
trip preview stops: 3
missing-origin distance/time: null/null
saved-trip replan same tripId: PASS
feedback persistence endpoint: 404 expected, deferred
```

Performance, CSV-default local mode, 10 runs per endpoint:

```text
city status p50/p95 ms: 0.43 / 0.87
POI search first page p50/p95 ms: 56.39 / 60.19
POI search q p50/p95 ms: 53.05 / 75.28
recommendation p50/p95 ms: 362.44 / 493.26
itinerary preview p50/p95 ms: 357.44 / 431.95
numeric latency threshold: not documented
```

Scientific/offline evaluation:

```text
recommendation fixture: phase2-recommendation-smoke-v1
trip preview fixture: phase2-trip-preview-smoke-v1
recommendation cases: 1
trip preview cases: 18
status: structural fixture only, no recommendation-quality or user-quality claim
```

CSV/PostgreSQL parity:

```text
status: PASS
compose file: docker-compose.phase1.yml
image: postgis/postgis:16-3.5-alpine
test: tests/phase1/phase1PostgresIntegration.test.js
result: 1 total, 1 passed, 0 failed, 0 skipped
covered: migration, rollback, reapply, import, idempotency, PostgresPoiRepository,
selected CSV/Postgres POI identity/provenance/null parity, source-filter counts,
recommendation smoke, itinerary smoke, and CSV default-runtime restoration
cleanup: disposable container and volume removed
```

## 2026-08-10 - Phase 4 Stage 4E Real Bounded Source Validation

Commands:

```text
python -m py_compile scripts\phase4_stage4e_prepare_real_snapshots.py
node --check src\modules\cityPackPreparation\sourceRecord.js
node --check src\modules\cityPackPreparation\realSnapshot.js
node --check src\modules\cityPackPreparation\cityPackBuild\cityPackBuilder.js
node --check scripts\phase4_stage4e_real_source_validation.js
node --test tests\phase4\phase4Stage4cEntityResolution.test.js tests\phase4\phase4Stage4dCityPackBuild.test.js tests\phase4\phase4Stage4eRealSourceValidation.test.js
```

Results:

```text
Syntax checks: PASS
Focused tests: 22 passed, 0 failed, 0 skipped
Normalized real bounded records: 76 valid, 0 invalid
High/probable/ambiguous/new: 6/3/1/66
Source duplicates: 3
Review queue: 70
Candidate build records: 9
Fixed-snapshot determinism: PASS
Record provenance: 76/76 complete
Field provenance: 760/760 complete
Commons media license metadata: 4/4 complete
Canonical POIs: 4166
Canonical SHA-256: 5cc6ba843e6c93cb0b5403a03c5557f06a2e5d34a74340b4d0b4d6262035f7ae
Runtime changed: no
```

Limitation: this is a small, partially canonical-overlap stress sample, not a
city-wide accuracy benchmark. The Stage 4D manifest does not yet promote
Commons per-file metadata to separate manifest entries.

## 2026-08-14 - Phase 5 Stage 5A Product E2E

```text
Canonical loader: PASS, 4173 unique POIs, 0 invalid, Stage 4S 7/7 loadable
Canonical SHA-256: dcb404cc8b5c7a9b5fd70df63039ab8f828c504270e22b12a671fa4ed61583f4
Traveler scenarios: 5 passed, 0 failed
Recommendation/preview/replan HTTP diagnostics: PASS
Saved-trip memory-adapter lifecycle and ownership isolation: PASS
Malformed/empty/unauthenticated errors: PASS, no raw stack exposed
Backend unavailable browser state: PASS, retry remains available
Browser E2E desktop/mobile/map: PASS, no final console/runtime errors
Backend syntax checks: PASS
npm.cmd test: PASS, 48 total, 47 passed, 0 failed, 1 guarded PostGIS skip
npm.cmd run build: PASS
npx.cmd eslint src/pages/urban-agent/TripPreviewDayMap.tsx src/utils/apiClient.ts: PASS
Clean frontend setup/build: PASS
Clean backend canonical retrieval: FAIL, Git LFS budget exceeded
```

Observed local endpoint latency after hot-path optimization:

```text
recommendation: 1.6-2.3 seconds across five bounded scenarios
trip preview: 1.5-1.8 seconds
replan: 1.6 seconds
```
## Phase 5 Stage 5B - 2026-08-14

- `npm.cmd run data:verify`: PASS; 4173 POIs, 0 duplicate canonical IDs,
  0 invalid core records, expected headers readable, approved size/SHA matched.
- `node --test tests/phase5/phase5RuntimeDataPackaging.test.js`: 4 passed,
  0 failed.
- `node --test tests/phase0/phase0CanonicalData.test.js`: 10 passed, 0 failed.
- Focused Stage 5A product smoke: 6 passed, 0 failed.
- Focused saved-trip and lifecycle smoke: 2 passed, 0 failed.
- Full `npm.cmd test`: 52 total, 51 passed, 0 failed, 1 guarded PostGIS skip.
- True clean clone with `GIT_LFS_SKIP_SMUDGE=1`: canonical retrieval PASS,
  `npm ci` PASS, verifier PASS, 12 focused tests PASS.
- Clean-clone HTTP smoke: startup PASS, EDA 4173, recommendations 6,
  trip-preview stops 6, configured production CORS origin PASS.
- Canonical SHA-256 remained
  `dcb404cc8b5c7a9b5fd70df63039ab8f828c504270e22b12a671fa4ed61583f4`.
## Phase 5 Stage 5C - 2026-08-14

- Backend `npm ci`: PASS; 0 production install vulnerabilities reported.
- Backend `npm run data:verify`: PASS; 4173 POIs, expected SHA, 0 duplicates,
  0 invalid core records.
- Backend focused pre-deploy suite: 12 passed, 0 failed.
- Backend production-config process smoke: PASS; loader 4173, configured CORS
  origin allowed, unapproved origin not trusted, process stopped.
- Frontend `npm ci`: PASS; existing 6 advisories reported (1 low, 5 high).
- Frontend `npm run build`: PASS; existing 1.41 MB chunk warning remains.
- Docker image build/check: NOT RUN; Docker CLI exists but no local daemon or
  standard Docker Desktop installation was available.
- Deployed backend/frontend staging smoke: NOT RUN, blocked by platform access.
- Deployed traveler scenarios, map, desktop/mobile, errors, cold start,
  performance, logs, and saved trips: PENDING, not counted as local passes.

## Phase 5 Stage 5D.1 destination geocoder - 2026-08-20

- `node --test tests/phase5/phase5DestinationGeocoding.test.js`: PASS,
  3 passed, 0 failed.
- `node --check src/services/destinationGeocodingService.js`: PASS.
- `node --check src/server.js`: PASS.
- `npm.cmd test`: PASS, 56 total, 55 passed, 0 failed, 1 guarded
  PostGIS integration skipped.
- Verified fail-closed behavior without provider configuration, normalized
  address/place output, no fake POI ID, attribution, Da Nang location bias,
  and invalid-coordinate rejection.
- Live provider/address verification: NOT RUN; provider approval and runtime
  configuration remain pending.

## Phase 5 Stage 5D.1 geocoder release-gate hardening - 2026-08-20

- Focused geocoder tests: PASS, 5 passed, 0 failed.
- JavaScript syntax checks: PASS for server, service, and rate limiter.
- Full backend suite: PASS, 58 total, 57 passed, 0 failed, 1 guarded PostGIS
  integration skipped.
- `git diff --check`: PASS.
- Covered provider allowlist/HTTPS enforcement, credential-bearing URL
  rejection, sanitized upstream failures, rate limiting, unsupported-city
  rejection, invalid coordinates, noncanonical IDs, and disabled-by-default
  behavior.
- Real staging provider, exact-address, authenticated routing, browser, and GPS
  checks: NOT RUN because no approved staging geocoder configuration is
  available. No real query was sent.
- Frontend privacy change: scoped ESLint PASS, TypeScript/production build PASS,
  and `git diff --check` PASS; no frontend test script exists.
## Phase 5 Stage 5C safe auto-deploy continuation - 2026-08-14

- Runtime payload preparation: PASS; 77 tracked allowlisted files plus one
  generated SHA manifest, with no LFS pointer or forbidden source directory.
- Payload deterministic packaging test plus focused product tests: 13 passed,
  0 failed, 0 skipped.
- Payload `npm ci --omit=dev`: PASS; 298 packages, 0 vulnerabilities reported.
- Payload `npm run data:verify`: PASS; 4173 POIs, 7220189 bytes, 0 duplicate
  canonical IDs, 0 invalid core records, approved SHA matched.
- Payload production-config startup: PASS on isolated port; exact Vercel origin
  received CORS permission and an unapproved origin did not.
- Firebase credentials were not injected into the local smoke process.
- Local Docker build: NOT RUN because no Docker daemon is available.
- Hugging Face remote sync: NOT RUN by design; branch review and first manual
  workflow dispatch remain required.

## Product hotfix - 2026-08-21

- Changed-backend syntax checks: PASS.
- Focused temporary-place tests: 3 passed, 0 failed.
- Full backend suite: 61 total, 60 passed, 0 failed, 1 guarded PostGIS skip.
- Live local geocoder: PASS for accented and unaccented Phuoc Tuong queries;
  each returned 7 bounded Photon results.
- HTTP trip smoke: PASS; all four hard includes scheduled, temporary place
  scheduled exactly once, request-time provenance exposed, and both daily end
  times remained before 20:00.
- Authenticated road-route smoke: 6/6 same-day segments passed; no overnight
  segment was generated.
- Memory-store save/replan smoke: PASS; same trip ID retained and the temporary
  place remained present with `canonical=false`.
- Frontend TypeScript/production build: PASS. Scoped ESLint for the three new
  focused files: PASS. Existing large-bundle warning and unrelated legacy lint
  debt remain.
- Browser review: PASS at 1440x1000 and 390x844 with no horizontal overflow;
  all-trip route, day filters, segment selection, search/add, pin fallback,
  navigation, Grab, and cleaned Map & Data layout were exercised.
- Canonical integrity: 4173 POIs; SHA-256
  `dcb404cc8b5c7a9b5fd70df63039ab8f828c504270e22b12a671fa4ed61583f4`;
  canonical CSV diff empty.

## Product hotfix final hardening - 2026-08-21

- Relevant backend suite: PASS, 10 passed, 0 failed. Covered geocoder guards,
  temporary-place validation/scheduling, memory-store save/reload/replan,
  owner-only lifecycle routes, and resolver-independent snapshot recovery.
- Changed-backend syntax checks and `git diff --check`: PASS.
- Frontend `npm.cmd run build`: PASS. Existing large-chunk warning remains.
- Scoped ESLint for `TravelerFullRouteModal.tsx`, `tripRoadRoutes.ts`, and
  `tripPlaceBridge.ts`: PASS. The broader legacy `PoiExperienceLayer.tsx`
  still reports three pre-existing errors and one warning outside the changed
  result-card block; unrelated lint debt was not modified.
- Browser complete-route case: PASS, 6/6 segments with normal total labels.
- Browser forced-failure case: PASS, 5/6 segments; partial distance/time labels,
  explicit coverage note, and dashed fallback without fabricated metrics.
- Coverage filtering: PASS for day 1, day 2, and all days; no overnight segment.
- External search: PASS, 7 results for each required accented/unaccented exact
  and generic Phuoc Tuong query. Cards displayed address and type context.
- Geocoder failure simulation: PASS; canonical `Cafe Phương` results and manual
  pin fallback remained available.
- Temporary-place E2E: PASS; saved request snapshot reloaded, routed, and
  replanned under the same trip ID with `canonical=false`.
- Mobile 390x844: PASS; no horizontal overflow in route summary or search cards.
- `npm.cmd run data:verify`: PASS, 4173 POIs, zero duplicate IDs, zero invalid
  core records, approved SHA unchanged; canonical CSV diff empty.

## Google Maps Platform search upgrade - 2026-08-24

- Focused backend tests: PASS, 16 passed, 0 failed.
- Full backend suite: PASS, 69 total, 68 passed, 0 failed, 1 guarded PostGIS
  integration skipped.
- Backend syntax and diff checks: PASS.
- Frontend TypeScript/production build: PASS; existing large-chunk warning only.
- Scoped ESLint for the new Google map, search service, and trip-place bridge:
  PASS, 0 errors and 0 warnings.
- Canonical verifier: PASS, 4173 POIs, 0 duplicate IDs, 0 invalid core rows,
  SHA-256 `dcb404cc8b5c7a9b5fd70df63039ab8f828c504270e22b12a671fa4ed61583f4`.
- Mocked Google contract tests: PASS for intent classification, reliable-GPS
  guard, 3/5/10 km radius expansion, out-of-radius rejection, address component
  matching, rooftop-only silent confirmation, false-exact rejection,
  autocomplete session/field bounds, Place Details, and provider Place ID
  preservation.
- Local browser fallback smoke: PASS at 1440x1000 and 390x844. The no-GPS
  near-me prompt, manual-pin mode, discovery map, and no-horizontal-overflow
  checks passed.
- Live Google tests: NOT RUN. `GOOGLE_MAPS_SERVER_API_KEY` and
  `VITE_GOOGLE_MAPS_API_KEY` were not configured; no production success is
  claimed.

## Phase 5 Admin authentication foundation - 2026-08-25

- Backend Admin security matrix: PASS, 10 passed, 0 failed. Covered missing and
  invalid tokens, missing/false/true Admin claim, sanitized errors, normal
  non-Admin authenticated access, safe paginated users, read-only capabilities,
  POI summary, health, blocked writes, no self-elevation route, and rejection of
  the former local Admin token/URL manipulation.
- Full backend suite: PASS, 79 total, 78 passed, 0 failed, 1 guarded PostGIS
  integration skipped.
- Backend JavaScript syntax and `git diff --check`: PASS.
- Frontend scoped ESLint: PASS for all changed TypeScript/TSX files.
- Frontend TypeScript and production build: PASS. The existing large main-chunk
  warning remains pre-existing technical debt; Admin remains a lazy chunk.
- Browser security smoke: PASS. Legacy Admin localStorage values plus Admin query
  parameters redirected to `/admin/login`, rendered zero Admin shells, rendered
  zero JourneyPreloaders, and had zero horizontal overflow at 390 px.
- Traveler runtime smoke: PASS. `/urban-agent` rendered, recommendations returned
  3 results, and trip preview returned 3 stops.
- Live Firebase Admin-user acceptance: not run; no production credential or user
  was used. Firebase verifier and `listUsers()` behavior were exercised with the
  approved mocked-token test path.
- Google provider regression: PASS through the full Phase 5 suite. Live status
  remains GOOGLE_LIVE_CONFIGURATION_PENDING.

## Phase 6 trust/freshness/reliability - 2026-09-04

- Focused backend trust/resilience tests: 9 passed, 0 failed.
- Frontend Phase 6 tests: 4 passed, 0 failed.
- Full backend suite: 93 total, 92 passed, 0 failed, 1 guarded PostGIS skip.
- Frontend production build: PASS; existing large-chunk warning remains.
- Local load baseline:
  - smoke: 20 requests, 7.7 req/s, p95 312.5 ms, peak concurrency 2,
    0 errors/429/timeouts/cache hits.
  - ramp: 120 requests, 7.4 req/s, p95 1691.5 ms, peak concurrency 12,
    0 errors/429/timeouts/cache hits.
  - spike: 240 requests, 7.3 req/s, p95 4298.1 ms, peak concurrency 30,
    0 errors/429/timeouts/cache hits.
- Local saturation observation: throughput plateaued near 7-8 req/s in the
  final loaded workstation run while
  p95 increased sharply. Keep local validation concurrency at or below 12;
  this is not a production SLA.
- Runtime rate-limit smoke: 200, 200, then 429 with Retry-After; the server
  remained responsive with HTTP 200 on the cities endpoint.
- Scope limitation: local CSV-backed single-process baseline only; no public
  provider, production DB, Firebase, or live partner endpoint was exercised.

## Phase 6 pre-merge targeted reliability gate - 2026-09-04

- Backend syntax checks: PASS.
- Targeted Phase 6 reliability/trust tests: 12 passed, 0 failed.
- Full backend suite: 96 total, 95 passed, 0 failed, 1 guarded PostGIS skip.
- HF runtime dependency closure: 6 passed, 0 failed; the new middleware is
  covered by the existing `src/middleware/` runtime allowlist.
- Frontend Phase 6 tests: 4 passed, 0 failed. Scoped ESLint and production build
  passed; the existing large-chunk warning remains.
- Controlled local admission spike: 240 requests, concurrency 30, 16 completed,
  0 HTTP 429, 224 HTTP 503, 0 timeout; p50 9.4 ms, p95 115.4 ms, p99 123.7 ms;
  max active 8, max pending 0, post-spike health responsive.
- Identical-request proof: 20 clients, 1 underlying provider execution, 19
  coalesced followers, and 1 follow-up cache hit. Logged keys were hashed; raw
  coordinates, query history, and auth-like test data were absent.
- Google audit: 54 backend and 11 frontend source-reference lines remain for
  optional legacy integration/configuration. Runtime state is
  `GOOGLE_PLACES_OPTIONAL_DISABLED`; an explicit enable flag plus credential is
  required. Controlled startup/search/recommendation/preview/route/trust flow
  observed zero Google network requests.
- Trust regressions: stale restaurant hours remained reference-only; hotel
  availability remained unverified/handoff-only; equal-strength conflict was
  explicit; GPS report created non-canonical evidence; forbidden B2B phrases
  were absent from user-facing source output.
- Canonical verifier: PASS, 4173 POIs, SHA-256
  `dcb404cc8b5c7a9b5fd70df63039ab8f828c504270e22b12a671fa4ed61583f4`.
  `AUTO_CREATE_NEW` remains false.


## 2026-11-10 — NaviGo bounded repository maintenance audit

Fresh FE/BE main SHAs verified through GitHub and full clone history. All original
branches and user workspace changes preserved. See docs/maintenance/ for branch
inventory, technology/runtime distinctions, gaps, tests and cleanup manifest.
Restored reviewed OSRM code/tests from 1d35f26; fixed matrix walk/zero longitude;
aligned six City Pack live-baseline expectations with approved Stage4T 4173 POIs.
Canonical bytes/hash, model weights, master context, production configuration and
deploy workflow unchanged. No deployment or remote branch deletion performed.
PRs remain subject to verification/review and production deployment prohibition.

Final maintenance checks: BE 403 tests / 388 PASS / 0 FAIL / 15 guarded SKIP; FE build and 19 tests PASS; Functions build PASS. Existing FE lint: 98 errors / 2 warnings. Live E2E NOT VERIFIED. Main preserved; no deploy or branch deletion.


## Remote publication blocked — verified connector response

Final verdict: **BLOCKED_BY_PERMISSIONS**.

- FE GitHub Git Trees create call returned HTTP 403: Resource not accessible by integration.
- BE GitHub Git Blobs create call returned HTTP 403: Resource not accessible by integration.
- Repository metadata advertised push=true, but the actual object-write operations
  are denied. No inference is made that repository-owner permission is missing;
  the connected integration's effective write capability is insufficient.
- No remote branch or commit was created; no push, PR creation, merge, workflow
  dispatch, production deployment or deletion occurred. No PR URL exists.
- Two local integration branches contain the reviewable changes. Patch files and
  prepared PR descriptions are available in the enclosing navigo-audit directory.
- FE main remains 3914e1c7b335deccb3d7c2c8162cac2dacb9864e;
  BE main remains be6d21ae31dfc9c74f7e4b56e87a23e4df10342a.
- To publish, restore effective Contents write and Pull requests write access for
  the GitHub integration to both named repositories. Do not bypass repository
  protection or use force push. Recheck current main before publishing.
- Even after access is restored, main merge would trigger deployment. This task
  prohibits automatic production deploy; no automatic merge is proposed.


## 2026-11-10 - NaviGo Git CLI publication recovery

Both original integration commits were normally pushed to integration/navigo-audit-2026-11-10; main unchanged. PR creation still blocked: connected GitHub app returns 403 on both PR-create calls, and gh is unavailable. FE build + 19 tests PASS; main/integration lint identical (98 errors, 2 warnings; zero regression). BE rerun: 403 total, 388 PASS, 0 FAIL, 15 existing SKIP. Functions build PASS; canonical 4173-POI bytes/hash unchanged; twelve generated Phase4 outputs restored to exact pre-test bytes. No runtime, baseline or fixture changes in recovery. All technology inventory modules retained; real model/Firebase/PostGIS/browser/live-provider E2E unverified. No branch deletion, force push, main push, merge, workflow dispatch or production deploy. Full evidence: docs/maintenance/NAVIGO_PUBLICATION_RECOVERY.md.


## Current final-integration status - 2026-11-10

The original integration branches have been pushed. Earlier statements that they exist only locally describe the initial blocked attempt and are superseded by this section and NAVIGO_PUBLICATION_RECOVERY.md.

GitHub CLI 2.103.3 is now installed. Secure interactive browser authentication has been started; no credentials were exported. The GitHub connector still returns 403 on PR creation. PR creation, branch-protection reads and safe remote CI dispatch await CLI authentication; no PR or merge is claimed.

FE remains documentation-only. Baseline lint remains FAIL (98 errors, 2 warnings), identical to main with zero new diagnostics; prior FE build/19 tests and BE full-suite/Functions/dataset results remain valid because runtime source is unchanged.

BE OSRM runtime files and routeBodyRegression tests are identical to fix/osrm-response-body. Its previously omitted workflow test invocation is now restored, and routeMatrixRegression is included as well. Focused configured test command rerun: 38 PASS, 0 FAIL, 0 SKIP. Production triggers/guards unchanged. workflow_dispatch against the integration ref takes the no-deploy branch; dispatch against main can deploy and is prohibited in this task.

Production merge is gated: backend main push may deploy when HF_AUTO_DEPLOY_ENABLED=true; main workflow_dispatch always deploys. FE Vercel production settings are not yet verified. No merge without evidence that production is unaffected or separate approval.

Verified full-ref Git bundle backups and ref manifests: D:/CD1_finance/navigo-audit/backups-final-integration/. Both bundles record complete history and pass git bundle verify. All original branch names/SHAs match existing audit evidence: FE 21/21, BE 49/49 unchanged. Current remote branches FE 22, BE 50 including integration branches. Deleted: 0; retained: 72. Cleanup deferred until integration is merged/verified and deployment usage is proven safe. Keep fix/osrm-response-body, clean and unique demo branches.

Technology inventory retained: orchestration, retrieval/recommendation/reranker, memory/feedback, Rete/backward chaining/Fuzzy Logic, itinerary/OSRM, Firebase/Auth/Functions, business scoring and City Pack/provenance. Real checkpoint runtime integration remains unverified. Canonical 4173-POI data and historical 4166 artifacts are unchanged.


## 2026-11-10 - Final PR publication and production gate

GitHub CLI login completed via Windows keyring. FE PR #21 and BE PR #44 created draft then Ready for Review, MERGEABLE/CLEAN with no review requests/reviews/unresolved threads at check time. BE safe integration-ref workflow run 42798289516 SUCCESS, 38/38 tests and payload/startup/CORS validation PASS; production sync SKIPPED. OSRM branch source/tests equivalent; missing workflow invocation restored plus matrix tests. main unchanged. HF_AUTO_DEPLOY_ENABLED=true and FE main Production deployment evidence block merge without separate approval. No merge, main push, production deploy, force push or branch deletion. All 70 original branch tips unchanged; 72 current branches preserved; full-ref bundles verified under navigo-audit/backups-final-integration. Existing full local suite/lint/Functions/data results retained, no source/data/fixture changes beyond existing integration. See docs/maintenance/NAVIGO_FINAL_INTEGRATION.md for exact evidence and limits.
# Trip graph first slice — 2026-11-10

`node --test tests/phase2/tripGraph.test.js tests/phase2/phase2TravelerApiV2Batch5.test.js`: 3 passed, including unauthenticated and cross-owner graph access checks. Frontend build and scoped lint passed; visual acceptance pending.

Follow-up: the same focused command passes 4 tests, including structured explanation and cross-owner explanation checks. Frontend build and scoped lint pass. Visual and live Firebase acceptance remain pending.

Second follow-up: focused tests cover unsupported questions and restricted stop-count retrieval; FE production build and graph component lint pass. Desktop/mobile visual and live Firebase acceptance remain pending.

Third follow-up: 7 focused BE tests pass (including ownership, options, media filter and mocked AI citation validation); FE build, graph component lint and 9 Phase 6 tests pass. Local desktop and mobile 390px demo exercised graph and option save with memory store. No live Firebase or OpenAI call; OSRM network unavailable in sandbox. No production readiness claim.

2026-11-11: 8 focused BE tests pass, including mocked Gemini structured output; frontend build and scoped lint pass. Synthetic live Gemini request succeeded. FE and BE local startup and authenticated development-mode graph smoke passed. Gemini key was not found in the generated frontend bundle. Live Firebase Admin remains unverified.

2026-11-11 Firebase follow-up: Firebase Admin initialization and a read-only Firestore query passed. The focused 8-test BE suite passed after isolating test mode from the local credentials and environment. A real authenticated trip persistence flow was not run.

2026-11-11 GraphRAG abstention fix: 9 focused BE tests passed, including empty-answer abstention and invalid citation validation. A live synthetic six-stop Gemini retry returned the expected abstention successfully. The user's actual request was not replayed to the provider.

2026-11-11 graph follow-up: 10 focused BE tests passed including option graph ownership, invalid option handling, same-day leg ordering and evidence. FE build and scoped graph lint passed. No real Firebase writes or visual acceptance were performed in this batch.

2026-11-11 alternative generation: 12 focused BE tests passed, including missing coordinates, stop order, snapshot safety and ownership; FE build, scoped lint and 9 FE Phase 6 tests passed. Verified UI on desktop and 390px mobile using an isolated memory fixture. A synthetic Firestore trip and option were created, verified and deleted; real Firebase Auth HTTP flow was not exercised. OSRM was unavailable in the sandbox.

2026-11-11 option explanation follow-up: 14 focused BE tests pass, covering origin-aware ordering, option explanation ownership and stale snapshot evidence. FE build and scoped lint pass. No live model call, real Firebase Auth E2E or visual acceptance was performed in this batch.


### Graph option stop schedule (2026-11-11)
- BE assessment and Batch 5 integration tests: 4 passed, using mocked route and authentication.
- FE build and targeted TripOptions ESLint: passed; bundle-size warning remains.
- Real Firebase Auth and desktop/mobile option-flow visual tests not performed in this batch.

### Road options and groundedness (2026-11-11)
- All 48 Phase 2 tests passed using test fixtures.
- FE build and targeted lint passed.
- Real OSRM matrix and synthetic HTTP assessment/apply passed without Firebase.
- Desktop/mobile visual check completed against in-memory fixture; fixed missing distanceKm afterward.
- Synthetic Gemini groundedness evaluation: 3/4 first pass, one provider error; failed case passed on retry. Small set is not a comprehensive quality evaluation.
- Real Firebase Auth and Firestore transaction integration not run: configured project is production; staging needed.

### Firebase emulator integration (2026-11-11)
Firebase Auth and Firestore emulators passed signup, verified-token authentication, ownership denial, assessment, transaction apply, backup and restore, stale conflict, and synthetic trip cleanup. Auth and Firestore were emulated, and OSRM responses were mocked for this test; no production Firebase data was changed. A separate synthetic in-memory test used real OSRM.

### Wikidata and model evaluation (2026-11-11)
Live Wikidata city and public POI source checks passed; a distant coordinate was excluded. The expanded eight-case synthetic Gemini evaluation scored 6/8; the other two encountered provider timeout, with a subsequent retry timing out or returning MODEL_UNAVAILABLE. This small synthetic set and model-based checking are not a comprehensive groundedness guarantee. Firebase emulator concurrent apply produced one success and one conflict; backup restore succeeded.

### Multi-day assessment and provider diagnostics (2026-11-12)
- All 53 Phase 2 tests passed; frontend build and scoped lint passed.
- Auth/Firestore Emulator passed cross-owner access, concurrent apply, stale token, backup/restore, and multi-day assumption including unknown distance (OSRM mocked).
- Desktop/mobile browser flow passed with memory fixture; warning and unknown total verified after correction.
- Synthetic Gemini evaluation 8/8 on rerun; live public Wikidata POI answer cited the expected Wikidata POI. Provider also returned transient errors in earlier attempts; coverage remains limited and evaluation is not an independent correctness guarantee.

### Graph MVP interaction and rollback — 2026-11-18
Implemented desktop Option/Stop/RouteLeg canvas controls, compact mobile hierarchy, day/trip collapse with retained selection, option-specific Leaflet preview, POI details and curated Commons media with license/attribution. Added authenticated saved-stop media and sanitized 5xx request-ID logs. 55 Phase 2 tests passed; focused HTTP media checks passed; Auth/Firestore Emulator rerun including graph/media ownership passed. FE build, graph/map scoped lint and 9 Phase 6 tests pass; flag-off build and browser old-flow edit/save passed. Full FE lint remains 98 existing errors/2 warnings. Canonical 4173/hash verified unchanged. See GRAPH_MVP_ACCEPTANCE.md for exact scope, changed files, rollback and remaining limits; no production write/deploy or physical-mobile certification.

### Canvas connectors and missing map tiles — 2026-11-18
Replaced reverse Bezier connectors with forward orthogonal option/day branches and vertical incoming-leg/stop chains. Fixed node heights keep anchors stable for long labels (clamped with full title). Added warm graph-paper 24px grid to desktop canvas. Updated four Leaflet tile consumers to OSM documented canonical https://tile.openstreetmap.org/{z}/{x}/{y}.png; day map reports tile errors and offers explicit retry without hiding the route. FE build and scoped graph/day-map lint passed. Browser fixture confirmed paper grid, forward chain and selected leg; OSM tile loads still failed in this environment, and the failure notice appeared. This is not proof that the user's network issue is resolved. No production data/configuration changed. Files: TripGraphCanvas.tsx, TripPreviewDayMap.tsx, PoiExperienceLayer.tsx, TravelerFullRouteModal.tsx, TravelerRouteModal.tsx. OSM policy: https://operations.osmfoundation.org/policies/tiles/.

### Optimization outcomes and compact graph details — 2026-11-18
Confirmed unauthenticated local :7860 saved-stop media request returns HTML Cannot GET (stale running backend, not a missing-photo response). Current source route remains owner-protected and requires BE restart to be served. Changed NO_IMPROVEMENT optimization responses to HTTP 200 with null option and outcome unchanged/insufficient_data based on evaluated-day count; no fake option created. Kept validation/readiness/provider errors as errors. Both optimizers accept poiSnapshot coordinates; dirty UI blocks optimization. Collapsed media, Q&A, algorithm disclosures; media fetched only when expanded, exact AI payload remains expandable before opt-in. Removed empty POI category/address/time lines. Tests: all 55 Phase 2 PASS including both optimization endpoints return 200 for ineligible fixtures and do not save an option; FE build/scoped lint PASS; browser fixture confirms compact layout and neutral insufficient-data result. No authenticated production trip data was read or written. Changed: BE tripAlternative.js, tripRoadAlternative.js, tripOptions.js, router.js, Batch5 tests; FE TripOptions.tsx, TripGraphExplorer.tsx. Remaining: restart user's old BE process; no claim of creating a better route for the user's production trip without inspecting its response/data.

### DNS loopback and Gemini IPv6 diagnosis — 2026-11-18
Read-only DNS diagnosis: tile.openstreetmap.org resolves to ::1 and 127.0.0.1 through the configured OS/router DNS; hosts contains no matching entry. This explains Chrome loopback-address-space refusal. No DNS/router/browser protection was changed and no tile proxy or IP pinning was introduced. User does not know which filtering component is active; domain resolution must be corrected at the network/filter source (or tested on another network).
Gemini synthetic request with configured model/key timed out at 20s under default ordering; identical IPv4-first request returned HTTP200 STOP. Added networkRuntime.configureNetwork on startup (ipv4first default, URBANAGENT_DNS_RESULT_ORDER=verbatim rollback). Added distinct sanitized model configuration/access/not-found/request/incomplete diagnostics through BE and FE. Focused 16 BE tests, FE build and scoped lint PASS. Initial sandbox probe failed EACCES; subsequent approved probes ran outside sandbox. No actual user trip or credentials were printed/sent to diagnostics output. Changed: networkRuntime.js, server.js, .env.example, tripGraphRag.js, router.js, tripGraph.test.js, TripGraphExplorer.tsx.

IPv4-first runtime full synthetic GraphRAG probe PASS: gemini_graph_retrieval, abstained=false, 1 cited source, model groundedness supported=true. No user trip data used. This verifies connectivity at test time, not future provider availability.

### Optimization button feedback — 2026-11-18
Replaced misleading save-button-only busy feedback with per-optimizer busy labels, nearby live progress/result/error panel and automatic reveal. Successful creation provides Xem kết quả selecting the created option; no-improvement and insufficient-data messages remain explicit. Concurrent optimize/assessment guarded; dirty editor stays blocked with guidance. Added eligible scrambled-order visual fixture with deterministic coordinate-based mocked OSRM table. Browser verified both buttons create actual options and result selection opens the road option (synthetic 6→3 km; distance 6.7→3.3 km). This is mock routing/UI evidence, not the user's trip or live routing verification. FE build and TripOptions scoped lint PASS. Changed FE TripOptions.tsx and BE tests/fixtures/optionVisualServer.js; no production data touched.


### NaviGo branding — 2026-11-21
- `npm.cmd run build`: PASS; existing bundle-size warning remains.
- Focused eslint on BrandMark, Layout, admin pages, auth, dashboard, landing, trust presentation, JourneyPreloader: PASS.
- `npm.cmd run test:phase6`: 9 passed, 0 failed.
- `npm.cmd run lint`: 98 errors, 2 warnings; existing failures also affect RolePages, PoiExperienceLayer, UrbanAgentPage and apiClient. No lint cleanup included in this branding change.
- Visual QA: NOT RUN; browser policy reported declined authority to open http://localhost:5173. No alternate access attempted. Source-level sizing and asset inspection only; no claim of rendered desktop/mobile verification.


### FE branding-only GitHub publication — 2026-11-21
User explicitly requested pushing only logo and UrbanAgent-to-NaviGo changes. Created commit 1718ad7dabe8d07bc30a6eefc6963b4f023f67c8 (18 files) on frontend main and pushed to origin/main. For mixed files, generated the index from HEAD plus name-only substitutions, preserving unrelated map, graph and API changes unstaged. Exported the exact staged snapshot to D:/NaviGo/branding-release-check and verified production build, BrandMark/Layout lint, 9 Phase 6 tests, and cached diff whitespace check. All passed (existing bundle warning remains). Local Graph/RAG, route/map and API work remains outside the commit; no BE code or production data published.


### Functional audit and paired GitHub review branches — 2026-12-12
Current audit: BE default 159 pass/1 skip; Phase4 253 pass/19 skip; FE build and 19 tests pass; scoped graph/map/API lint pass; full FE lint remains 98 errors/2 warnings. Auth/Firestore Emulator integration and generated-option persistence/cleanup pass. Real OSRM synthetic assess/apply/backup pass; real configured AI synthetic groundedness smoke 8/8 pass. Runtime payload production startup/CORS/auth/data checks pass. Functions TypeScript build passes with local Node24 versus declared Node22 warning. Fixed test setup and missing-history skip, enabled production mode in Docker, excluded credential JSON from build/Git, and made option Firestore diagnostic emulator-only. Canonical 4173/hash unchanged; test-generated fixture changes restored. Not 100% product/production complete: media covers one landmark, hours/traffic unknown, fresh rendered UI and production Firebase E2E not verified; HF currently sleeping. Publishing paired feature branches only; no main merge/deploy. Details: FUNCTIONAL_AUDIT_2026_12_12.md.


### Authorized Hugging Face production deployment — 2026-12-12
The user explicitly requested deploying the checked backend to its existing Hugging Face Space, superseding the earlier hold on deployment for this BE release. Fast-forwarded BE main from 0382b22570cff06fe72975405e4a447d94d465b3 to 5765f209b32a1d579ebd9c72b81d038f12c01e44 through a normal push (no force, workflow changes or protection bypass). Existing deploy-huggingface-space.yml run 48952992218 succeeded, including focused tests, payload install/data/startup/CORS and the HF sync step: https://github.com/nhatnguyen1607/POI-urban-danang-BE/actions/runs/48952992218 .
HF Space nhttngy/back-end received commit 848535759697f747f251c0baaa4134d43a8e382f; its public runtime manifest points to the exact BE source commit and 109 files. Observed BUILDING -> APP_STARTING -> RUNNING with no runtime error. Public https://nhttngy-back-end.hf.space/api/v2/cities returned HTTP200 and exact CORS origin https://poi-urban-danang-fe.vercel.app. Graph, options and saved-stop media routes returned HTTP401 without authentication. Explain OPTIONS returned HTTP200 (valid successful preflight) with the exact origin, POST method and authorization/content-type headers. The initial smoke assertion expected only 204; corrected the check to accept successful 2xx and verify actual allow headers. All final readiness checks pass.
No trip data, Firebase records, secrets or Space variables were modified. No authenticated production user flow or LLM call was tested on HF. FE main was not changed. This record is published on the review branch only, leaving BE main and deployed source at 5765f20 to avoid another deployment for documentation alone. Local evidence: D:/NaviGo/audit-2026-12-12/hf-deployment.json.


### Production FE Graph UI and Gemini image defaults — 2026-12-12
User reported that the deployed product did not show graph/RAG. Confirmed the production FE UrbanAgentPage bundle had none of the graph/optimization/explain strings; FE main was still e34e801 although the tested a088a05 feature branch existed. Fast-forwarded FE main to a088a059c2c493bde35338d9813a56a3a3b08258. Vercel production deployment 8492841029 succeeded (Dthz1kcfuBW8q8SmVrgoaqfBAEpQ); the production alias now serves UrbanAgentPage-598g3LkB.js with graph controls, road optimization and explain endpoint code. Graph is displayed only for an opened saved trip; question UI is under Hỏi về hành trình.
User confirmed GEMINI_API_KEY has already been added to Hugging Face Secrets. No HF credential is available locally and no key was requested, printed, copied or changed. Added explicit non-secret image defaults URBANAGENT_AI_PROVIDER=gemini, URBANAGENT_GEMINI_MODEL=gemini-3.5-flash-lite (same model used in the passing local live synthetic probe), URBANAGENT_GRAPH_RAG_ENABLED=true. Existing per-request consent and deployment variable overrides remain respected. Local packaging/data/GraphRAG tests passed. This is deployment configuration, not a cloud-user GraphRAG E2E claim; no production saved-trip or Firebase data was accessed.


### Paired production Graph/RAG rollout verified — 2026-12-12
FE production main is a088a059c2c493bde35338d9813a56a3a3b08258; Vercel deployment 8492841029 succeeded and the public alias serves Graph, Hỏi về hành trình, consent UI, optimization and explain code (UrbanAgentPage-598g3LkB.js). BE main is ecd3df4f3080f9c5b280b8bf95f0df486358a7b1; workflow run 48956002916 succeeded; HF source commit is 502a9e4f45db531dfa7bb52f876571522f9784ed. Observed the new image progress through RUNNING_BUILDING/RUNNING_APP_STARTING to RUNNING with no error. The first API request timed out during the transition; subsequent public cities request returned HTTP200 with ok=true. Docker image defaults now select Gemini, gemini-3.5-flash-lite and GraphRAG enabled; existing explicit HF variables can override image defaults. The user confirmed GEMINI_API_KEY is in HF Secrets. No secret was read/changed and no authenticated production GraphRAG question was submitted; runtime AI completion for the user's real account is not claimed. Local deployment evidence is in audit-2026-12-12/fe-production-graph.json and hf-gemini-cities.json. This documentation follow-up is pushed only to the review branch, avoiding another build for documentation alone.


### Trip graph connectors and expanded view — 2026-12-12
Updated FE TripGraphCanvas, TripGraphView, and TripGraphExplorer. Rounded connectors and distinct option, day, segment, and stop cards preserve route order and retain the graph-paper background. Desktop and mobile can open the graph in a viewport-sized dialog with Fit, zoom, and a close button. Native dialog handles Escape and focus return. The dialog stays open during option changes while the next snapshot loads. Segment details are visible inside the dialog.
FE build, scoped ESLint, 19 existing tests, rendered markup checks for stop order, selection, paths, collapse and pending options, and diff whitespace checks passed. Full FE lint still reports 98 errors and 2 warnings. Desktop/mobile browser interaction was not rechecked after the localhost browser permission denial. No backend runtime or production deployment change in this batch.


### Expanded graph release checks — 2026-12-12
FE commit 1cc53a6ec4641e763294f1b1d5577f09b6e7f2c9 changes TripGraphCanvas, TripGraphView and TripGraphExplorer. Build, 19 existing tests, focused lint and diff whitespace checks passed. DOM simulation at desktop 1380x740 and mobile inner viewport 374x654 verified expanding, scaling to fit both axes, zoom, selecting a segment and its stop, keeping the modal open during an option fetch, applying the new display order, collapsing a day, and closing. Native browser focus and physical layout were not checked because saved browser permission blocks localhost:5173. The BE runtime was not changed. The FE feature branch was pushed for Vercel Preview while production awaits the decision about this validation gap.


### Expanded graph on FE production — 2026-12-12
Vercel Production deployment 8493368267 succeeded after fast-forwarding FE main to 1cc53a6ec4641e763294f1b1d5577f09b6e7f2c9. The public NaviGo route /urban-agent serves UrbanAgentPage-CwysS_ov.js with the expanded dialog and Fit controls. Production asset verification and earlier simulated desktop/mobile interaction checks passed. Visual inspection in a browser remains unverified because local browser access is blocked.


### Close an itinerary and start a new trip — 2026-12-16
UrbanAgentPage now shows a new-itinerary action by the trip prompt and a close action on the active saved trip. Both reset the planner and focus the empty prompt after confirmation when there are unsaved edits or a draft. The saved trip stays in the list. Closing also clears the active trip ID in session storage, so the next preview and save use the creation endpoints. A delayed graph option response updates the saved list without reopening a closed trip. Opening another saved trip protects unsaved edits and locks planner actions while loading.

FE build and 19 existing tests passed. An isolated DOM interaction check covered canceling discard, closing, keeping the saved trip, ignoring a delayed graph response in the editor, refreshing the cleared session, previewing a new plan and saving it through POST. Full lint still reports the existing 98 errors and 2 warnings. Browser visual inspection and deployment were outside this local verification.
