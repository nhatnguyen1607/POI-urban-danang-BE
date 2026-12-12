---
title: Danang UrbanAgent AI Backend
emoji: 🧭
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Danang UrbanAgent AI - Backend

Backend Node.js/Python cho Danang UrbanAgent AI.

## Cau truc chinh

```text
src/                 API server, Python inference, expert system, encoder
data/                Du lieu POI local
artifacts/model/     Bao cao/metric/model artifacts theo version
config/              Cau hinh local
storage/uploads/     File upload runtime
scripts/             Script tien xu ly/tao tai lieu
docs/pisi_2026/      Ho so PISI
```

## Chay local

```bash
npm install
npm start
```


## Trip graph and reviewed options

Graph/options endpoints are owner-scoped under `/api/v2/trips/:tripId`. Use `.env.example` for server-only provider/model configuration; never put Gemini/OpenAI or Firebase Admin keys in frontend variables. To roll back graph endpoints set `URBANAGENT_TRIP_GRAPH_ENABLED=false`; AI explanation additionally requires `URBANAGENT_GRAPH_RAG_ENABLED=true` and explicit per-request consent.

Acceptance and remaining limits: [functional audit](docs/rebuild/FUNCTIONAL_AUDIT_2026_12_12.md), [Graph MVP acceptance](docs/rebuild/GRAPH_MVP_ACCEPTANCE.md). For isolated persistence tests start Auth/Firestore emulators on 127.0.0.1:19099/18080 with demo-navigo-test, then run `node scripts/verify_graph_firebase_emulator.js --emulator` or `node scripts/verify_graph_option_firestore.js --emulator`. Do not run write tests against production Firebase.
