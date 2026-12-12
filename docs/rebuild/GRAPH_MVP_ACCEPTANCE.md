# Graph MVP acceptance — 2026-11-18

Scope: local MVP acceptance, synthetic fixtures and Firebase Auth/Firestore Emulator. No deployment or production-write certification.

| Criterion | Implementation and evidence |
| --- | --- |
| Access isolation | Authenticated trip ownership gates graph, option and saved-stop media routes. Cross-owner graph/media deny with 404, missing auth 401. HTTP tests and Emulator verified-token flow pass. Only owner access is supported; no collaborator-sharing feature is claimed. |
| Real options | Canvas exposes current itinerary and stored options from owner-checked API; selecting an option fetches its snapshot. No filler options or duplicate placeholders. Ineligible optimizations do not create an option. |
| Ordered stops and legs | Desktop scroll/zoom canvas shows option/day/stop/leg controls, including unknown inbound legs. Selecting a leg opens saved planner measurements/source with explicit estimates and selects its endpoint on the option map. Selected polyline is highlighted; clicking a polyline selects its destination leg. Snapshot times and freshly requested map route estimates are identified separately. No inter-day route is invented. |
| POI/media | Selected snapshot exposes name, category, address and times, preserving unknowns. Curated public photo is matched only to Dragon Bridge exact aliases inside the reviewed coordinate envelope. Commons attribution, license/source links, year and changes notice displayed; unknown/failed media explicit. See COMMONS_MEDIA_DECISION.md. The canonical catalog has no exact Dragon Bridge row; this works for authenticated saved user-added landmark stops without creating catalog POIs. |
| Mobile selection/collapse | At 390px use compact connected hierarchy instead of the desktop canvas. Shared selection with Leaflet markers; per-day and whole-trip collapse retain selection, indicate hidden selected stop and hide corresponding map. Option browsing is isolated from the current editor until reviewed apply. |
| Regression and rollback | 55 Phase 2 tests pass. Additional positive media HTTP checks and cross-owner checks pass; Auth/Firestore Emulator rerun passes apply/restore/concurrency and new graph/media isolation. FE build, graph/map scoped ESLint and 9 Phase 6 tests pass. FE production build with flag false passes and excludes graph UI/optimization endpoint strings. Backend flag-off HTTP test saves/reads/updates/deletes trips while rejecting graph additions. Browser flag-off flow opened, edited/replanned and saved a trip, showing “Đã lưu thay đổi.” |

## Visual checks

In-app browser: desktop canvas option selection and RouteLeg unknown state; mobile 390×844 option browse, marker selection updates stop controls, collapse retains selected-stop indicator and hides the day map; original Commons Dragon Bridge image loads with all attribution. Separate FE and BE instances with both graph flags false: old itinerary/map UI remains, graph absent, edit and save succeed. Fixtures use local demo authentication and memory persistence. Emulator tests separately verify genuine emulator-issued tokens against Admin SDK; routing is mocked there. No physical handset or cloud Firebase E2E certification.

The final polyline click/highlight wiring is build/lint verified; the browser flow verified marker selection, not a dedicated polyline click. Fresh map OSRM calls in the synthetic browser fixture fell back transparently to dashed estimates; this batch does not claim a live OSRM visual route acceptance.

## Rollback

FE: set `VITE_TRIP_GRAPH_ENABLED=false`, restart Vite or rebuild deployed assets. BE: set `URBANAGENT_TRIP_GRAPH_ENABLED=false`, restart server. Optionally disable model explanation separately with `URBANAGENT_GRAPH_RAG_ENABLED=false`. Disabling keeps saved trips/options intact. Restore flags and restart/rebuild to re-enable. Current flag defaults are intentionally unchanged.

## Remaining operational limits

- Full FE lint still reports 98 errors and 2 warnings in pre-existing code; scoped changed graph/map files pass. Build retains existing large-chunk warning.
- Media coverage is one curated landmark, not a photo for every POI. No ambiguous POI matching or nearby-business photo substitution.
- Route durations are estimates, opening hours/live traffic unverified. Emulator proves server ownership/transactions, not deployed Firestore client security rules (Admin SDK bypasses them).
- Graph snapshot bounded to 100 stops and 20 saved options. No production configuration/data/deployment changed; canonical 4173 rows and manifest hash verified unchanged.

## Changed files in this batch

BE: `tripGraph.js`, `router.js`, `mediaRegistry.js`, `requestContext.js`; Phase 2 graph/Batch 5 tests; `verify_graph_firebase_emulator.js`; local `optionVisualServer.js`; this acceptance record, Commons source decision, CURRENT_STATE, TEST_REPORT, WORKLOG and DECISIONS.

FE: `TripGraphCanvas.tsx`, new `TripGraphView.tsx`, `TripGraphExplorer.tsx`, `TripPoiMedia.tsx`, `TripPreviewDayMap.tsx`. Earlier workspace changes are preserved.
