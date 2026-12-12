# NaviGo functional audit — 2026-12-12

Verdict: the Graph/options/RAG implementation passes the checks below and is ready for review on GitHub. This is not certification that all product features or the production deployment are complete.

## Current verification

| Area | Result | Evidence and limits |
| --- | --- | --- |
| BE default regression suite | 159 passed, 1 skipped, 0 failed | Canonical POIs, retrieval/planner, saved trips, ownership, options, GraphRAG contracts, route/provider, admin/partner/trust contracts. PostGIS integration needs an isolated database and was skipped. |
| City Pack Phase 4 suite | 253 passed, 19 skipped, 0 failed | Historical replay artifacts and operations from another machine are absent. Skips are not passes. |
| FE production build and tests | Build passed; 19 tests passed | Partner/trust and image upload unit tests. Existing large-bundle warning remains. |
| FE static checks | New graph/map files and API client pass scoped lint | Full lint still has 98 errors and 2 warnings in existing pages. Full lint is not green. |
| Auth/Firestore Emulator | Passed | Emulator-issued tokens, owner/cross-owner graph and media, assessment, atomic apply/backup, restore, stale/concurrent rejection, multi-day assumptions and cleanup. No production writes. |
| Generated distance option on Firestore Emulator | Passed | Actual saved generated option, graph projection, ownership and removal; emulator-only script now cannot target cloud Firestore. |
| Real OSRM, synthetic in-memory trip | Passed | Assess, apply, selected order, backup. No Firebase access or real user location. Not a certification of motorbike restrictions/current traffic. |
| Real configured AI API, synthetic trip | 8/8 passed | Saved reason, unknown hours/price/weather/rating/traffic, prompt-injection abstention, saved route estimate. Tiny smoke set, not a comprehensive groundedness benchmark. No user data sent. |
| Feature flags | Passed | Backend flag-off regression preserves legacy save/read/update/delete; FE flag-off build excludes graph optimizer endpoints. Fresh visual rollback was not performed. |
| Runtime package | Passed | 109 files, static dependency closure, dataset verification, actual production-mode startup, cities HTTP200, exact-origin CORS, no-token HTTP401 and invalid-token fail-closed HTTP503 without configured Admin credentials. Expert System initialization completed. Existing dependencies reused; no Linux Docker execution in this audit. |
| Canonical data | Unchanged | 4173 POIs; SHA-256 dcb404cc8b5c7a9b5fd70df63039ab8f828c504270e22b12a671fa4ed61583f4. Generated Phase 4 fixture side effects restored, no dataset publication. |
| Firebase Functions | TypeScript build passed | Installed locked dependencies. Local Node24 differs from declared Functions Node22; deployment not tested. |
| Hugging Face public runtime | SLEEPING at inspection | Public source SHA 5125c87c174538f0ed36679cd946c80efbd9541c, lastModified 2026-11-10. Does not prove the old startup timeout is resolved. Space not restarted or deployed. |

## Fixes made during audit

- Initialized test/memory environment before importing server configuration in the route regression test, avoiding the developer's local Firebase credentials in that test.
- Marked the historical Stage 4T replay-dependent check skipped with an explicit reason when its required external artifacts are absent. Other canonical/sidecar integrity checks continue to run.
- Added every Graph/RAG runtime dependency to the Git index so deterministic runtime packaging no longer omits required untracked modules.
- Forced NODE_ENV=production in the Docker image so development token fallback cannot be selected by an unset environment.
- Excluded service account JSON files from Git and Docker contexts. The .env and Admin credentials are not part of the publication.
- Restricted the old direct Firestore option verification script to the isolated demo Auth/Firestore emulators, ignoring cloud credentials.

## Functional scope and remaining work

- Graph supports real options, ordered stops/RouteLeg interactions, paper canvas, compact mobile hierarchy, map selection/collapse and independent option preview. No new rendered desktop/mobile inspection in this audit: earlier localhost browser permission was declined and no alternate access was attempted. Historical visual checks are recorded in GRAPH_MVP_ACCEPTANCE.md.
- Optimizers preserve each day's membership, enumerate only bounded days (at most 8 stops), and return explicit no-improvement/insufficient-data outcomes. Road routing uses OSRM driving estimates; walking/cycling option optimization and live traffic/opening-hour verification are not implemented.
- Applying a reviewed option preserves its order, rechecks road/time estimates, rejects stale/conflicting state and creates an atomic backup. A maximum of 20 saved options includes backups.
- Media registry currently covers one curated Dragon Bridge photo, with source/license attribution and an exact name/location gate. It does not provide photos for every catalog POI.
- GraphRAG uses saved trip/route evidence plus opt-in Wikidata matching and a model-based evidence check. Wikidata coverage is bounded and strict; no claim of universal independent corroboration or zero hallucinations. Wikipedia article retrieval is not implemented.
- Production cloud Firebase Auth/UI E2E, deployed client Firestore rules, production save/apply flows, live desktop/mobile map tiles and physical devices were not verified.
- The research training repository/checkpoint loss definition remains absent; the JavaScript runtime reranker is not neural model fine-tuning. PostGIS, paid partner booking/payment and deployed heavy model availability are not certified by this audit.
- Full lint cleanup and bundle size reduction remain separate maintenance work.

## Publication and rollout

Publish paired BE and FE feature/navigo-graph-rag-2026-12-12 branches for review. Main is linked to deployment; do not merge, dispatch workflows, change production flags or deploy during this audit. Backend graph is enabled unless URBANAGENT_TRIP_GRAPH_ENABLED=false; frontend graph is included unless VITE_TRIP_GRAPH_ENABLED=false; AI additionally requires URBANAGENT_GRAPH_RAG_ENABLED=true, a configured provider/model/key, and explicit user consent.

Logs are local under D:/NaviGo/audit-2026-12-12; no credentials or local .env files are published.


### Authorized Hugging Face production deployment — 2026-12-12
The user explicitly requested deploying the checked backend to its existing Hugging Face Space, superseding the earlier hold on deployment for this BE release. Fast-forwarded BE main from 0382b22570cff06fe72975405e4a447d94d465b3 to 5765f209b32a1d579ebd9c72b81d038f12c01e44 through a normal push (no force, workflow changes or protection bypass). Existing deploy-huggingface-space.yml run 48952992218 succeeded, including focused tests, payload install/data/startup/CORS and the HF sync step: https://github.com/nhatnguyen1607/POI-urban-danang-BE/actions/runs/48952992218 .
HF Space nhttngy/back-end received commit 848535759697f747f251c0baaa4134d43a8e382f; its public runtime manifest points to the exact BE source commit and 109 files. Observed BUILDING -> APP_STARTING -> RUNNING with no runtime error. Public https://nhttngy-back-end.hf.space/api/v2/cities returned HTTP200 and exact CORS origin https://poi-urban-danang-fe.vercel.app. Graph, options and saved-stop media routes returned HTTP401 without authentication. Explain OPTIONS returned HTTP200 (valid successful preflight) with the exact origin, POST method and authorization/content-type headers. The initial smoke assertion expected only 204; corrected the check to accept successful 2xx and verify actual allow headers. All final readiness checks pass.
No trip data, Firebase records, secrets or Space variables were modified. No authenticated production user flow or LLM call was tested on HF. FE main was not changed. This record is published on the review branch only, leaving BE main and deployed source at 5765f20 to avoid another deployment for documentation alone. Local evidence: D:/NaviGo/audit-2026-12-12/hf-deployment.json.


### Paired production Graph/RAG rollout verified — 2026-12-12
FE production main is a088a059c2c493bde35338d9813a56a3a3b08258; Vercel deployment 8492841029 succeeded and the public alias serves Graph, Hỏi về hành trình, consent UI, optimization and explain code (UrbanAgentPage-598g3LkB.js). BE main is ecd3df4f3080f9c5b280b8bf95f0df486358a7b1; workflow run 48956002916 succeeded; HF source commit is 502a9e4f45db531dfa7bb52f876571522f9784ed. Observed the new image progress through RUNNING_BUILDING/RUNNING_APP_STARTING to RUNNING with no error. The first API request timed out during the transition; subsequent public cities request returned HTTP200 with ok=true. Docker image defaults now select Gemini, gemini-3.5-flash-lite and GraphRAG enabled; existing explicit HF variables can override image defaults. The user confirmed GEMINI_API_KEY is in HF Secrets. No secret was read/changed and no authenticated production GraphRAG question was submitted; runtime AI completion for the user's real account is not claimed. Local deployment evidence is in audit-2026-12-12/fe-production-graph.json and hf-gemini-cities.json. This documentation follow-up is pushed only to the review branch, avoiding another build for documentation alone.
