const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const http = require('node:http');
const path = require('node:path');
const test = require('node:test');

const fixture = require('../fixtures/phase2/tripPreviewQueries.json');

const DEFAULT_CITY_ID = 'da-nang';

function requestJson({ port, method = 'GET', path: requestPath, headers = {}, body }) {
  return new Promise((resolve, reject) => {
    const payload = body === undefined ? null : JSON.stringify(body);
    const req = http.request({
      hostname: '127.0.0.1',
      port,
      method,
      path: requestPath,
      headers: {
        ...headers,
        ...(payload ? { 'content-type': 'application/json', 'content-length': Buffer.byteLength(payload) } : {}),
      },
    }, (res) => {
      const chunks = [];
      res.on('data', (chunk) => chunks.push(chunk));
      res.on('end', () => {
        const text = Buffer.concat(chunks).toString('utf8');
        let parsed = null;
        try {
          parsed = text ? JSON.parse(text) : null;
        } catch (_) {
          parsed = null;
        }
        resolve({ statusCode: res.statusCode, body: parsed, text });
      });
    });
    req.on('error', reject);
    if (payload) req.write(payload);
    req.end();
  });
}

async function waitForTravelerApi(port, child) {
  const startedAt = Date.now();
  while (Date.now() - startedAt < 45000) {
    if (child.exitCode !== null) {
      throw new Error(`Server exited before readiness check completed with code ${child.exitCode}`);
    }
    try {
      const response = await requestJson({ port, path: '/api/v2/cities' });
      if (response.statusCode === 200) return;
    } catch (_) {
      // Keep polling until the child server is ready.
    }
    await new Promise((resolve) => setTimeout(resolve, 750));
  }
  throw new Error('Timed out waiting for traveler API readiness');
}

async function stopServer(child) {
  if (!child || child.exitCode !== null) return;
  child.kill();
  const exited = await new Promise((resolve) => {
    const timeout = setTimeout(() => resolve(false), 5000);
    child.once('exit', () => {
      clearTimeout(timeout);
      resolve(true);
    });
  });
  if (exited) return;
  child.kill('SIGKILL');
  await new Promise((resolve) => child.once('exit', resolve));
}

function unsignedDevToken(uid) {
  const encode = (value) => Buffer.from(JSON.stringify(value)).toString('base64url');
  return `${encode({ alg: 'none', typ: 'JWT' })}.${encode({
    sub: uid,
    user_id: uid,
    email: `${uid}@urbanagent.local`,
    role: 'customer',
  })}.dev-signature`;
}

function authHeader(uid) {
  return { authorization: `Bearer ${unsignedDevToken(uid)}` };
}

function savedTripPayload(title = 'Hai ngày ở Đà Nẵng') {
  const input = fixture.cases.find((item) => item.id === 'two-day-balanced-trip')?.input ||
    fixture.cases.find((item) => item.id === 'one-day-balanced-trip').input;
  return {
    title,
    cityId: DEFAULT_CITY_ID,
    query: input.query,
    startDate: input.trip?.date,
    dayCount: input.trip?.dayCount || 2,
    dailyWindow: input.trip?.dailyWindow,
    dayWindows: input.trip?.dayWindows || [],
    pace: input.trip?.pace,
    transport: input.trip?.transport,
    includedPoiIds: input.constraints?.mustIncludePoiIds || [],
    excludedPoiIds: input.constraints?.excludePoiIds || [],
    request: input,
    preview: {
      tripId: null,
      persisted: false,
      preview: true,
      dayCount: input.trip?.dayCount || 2,
      days: [],
      stops: [],
      warnings: [],
    },
  };
}

test('graph disabled preserves saved-trip lifecycle and denies graph additions', { timeout: 60000 }, async () => {
  const port = 27000 + Math.floor(Math.random() * 1000);
  const child = spawn(process.execPath, ['src/server.js'], {
    cwd: path.join(__dirname, '..', '..'),
    env: { ...process.env, NODE_ENV:'test', PORT:String(port), URBANAGENT_SAVED_TRIPS_STORE:'memory', URBANAGENT_TRIP_GRAPH_ENABLED:'false', URBANAGENT_GRAPH_RAG_ENABLED:'false', URBANAGENT_POI_REPOSITORY:'' },
    stdio:'ignore',
  });
  try {
    await waitForTravelerApi(port, child);
    const headers = authHeader('rollback-owner');
    const saved = await requestJson({port,method:'POST',path:'/api/v2/trips',headers,body:savedTripPayload('Flag off')});
    assert.equal(saved.statusCode,201);
    const base = `/api/v2/trips/${saved.body.data.trip.tripId}`;
    assert.equal((await requestJson({port,path:base,headers})).statusCode,200);
    for (const suffix of ['/graph','/options','/stops/anything/media']) assert.equal((await requestJson({port,path:base+suffix,headers})).statusCode,404);
    for (const suffix of ['/explain','/options','/options/optimize','/options/optimize-road','/options/anything/assess','/options/anything/apply']) assert.equal((await requestJson({port,method:'POST',path:base+suffix,headers,body:{}})).statusCode,404);
    assert.equal((await requestJson({port,method:'PATCH',path:base,headers,body:{title:'Still editable'}})).statusCode,200);
    assert.equal((await requestJson({port,method:'DELETE',path:base,headers})).statusCode,200);
  } finally { await stopServer(child); }
});

test('Phase 2 Batch 5 saved trips require auth, preserve ownership, and keep preview explicit', {
  timeout: 120000,
}, async () => {
  const port = 25000 + Math.floor(Math.random() * 1000);
  const child = spawn(process.execPath, ['src/server.js'], {
    cwd: path.join(__dirname, '..', '..'),
    env: {
      ...process.env,
      NODE_ENV: 'test',
      PORT: String(port),
      URBANAGENT_SAVED_TRIPS_STORE: 'memory',
      URBANAGENT_TRIP_GRAPH_ENABLED: 'true',
      URBANAGENT_POI_REPOSITORY: '',
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  const logs = [];
  child.stdout.on('data', (chunk) => logs.push(chunk.toString('utf8')));
  child.stderr.on('data', (chunk) => logs.push(chunk.toString('utf8')));

  try {
    await waitForTravelerApi(port, child);

    const unauthenticated = await requestJson({
      port,
      method: 'POST',
      path: '/api/v2/trips',
      body: savedTripPayload(),
    });
    assert.equal(unauthenticated.statusCode, 401);

    const preview = await requestJson({
      port,
      method: 'POST',
      path: '/api/v2/trips/preview',
      body: fixture.cases.find((item) => item.id === 'one-day-balanced-trip').input,
    });
    assert.equal(preview.statusCode, 200, logs.join('').slice(-1000));
    assert.equal(preview.body.data.trip.persisted, false);

    const emptyList = await requestJson({
      port,
      path: '/api/v2/trips',
      headers: authHeader('user-a'),
    });
    assert.equal(emptyList.statusCode, 200);
    assert.equal(emptyList.body.data.total, 0);

    const created = await requestJson({
      port,
      method: 'POST',
      path: '/api/v2/trips',
      headers: authHeader('user-a'),
      body: savedTripPayload(),
    });
    assert.equal(created.statusCode, 201);
    assert.equal(created.body.data.trip.title, 'Hai ngày ở Đà Nẵng');
    const tripId = created.body.data.trip.tripId;
    assert.ok(tripId);

    const graphPath = `/api/v2/trips/${tripId}/graph`;
    const mediaPath = `/api/v2/trips/${tripId}/stops/anything/media`;
    assert.equal((await requestJson({port,path:mediaPath})).statusCode,401);
    assert.equal((await requestJson({port,path:mediaPath,headers:authHeader('user-b')})).statusCode,404);
    const mediaTrip = await requestJson({ port, method:'POST', path:'/api/v2/trips', headers:authHeader('media-owner'), body:{ ...savedTripPayload('Media identity fixture'), preview:{stops:[{stopId:'bridge',order:1,dayNumber:1,poi:{name:'Cầu Rồng',location:{lat:16.061,lon:108.227}}}],days:[],warnings:[]} } });
    assert.equal(mediaTrip.statusCode,201);
    const mediaBase = `/api/v2/trips/${mediaTrip.body.data.trip.tripId}`;
    const noAlternative = await requestJson({port,method:'POST',path:mediaBase+'/options/optimize',headers:authHeader('media-owner'),body:{}});
    assert.equal(noAlternative.statusCode,200);
    assert.equal(noAlternative.body.data.outcome,'insufficient_data');
    assert.equal(noAlternative.body.data.option,null);
    const noRoadAlternative = await requestJson({port,method:'POST',path:mediaBase+'/options/optimize-road',headers:authHeader('media-owner'),body:{}});
    assert.equal(noRoadAlternative.statusCode,200);
    assert.equal(noRoadAlternative.body.data.outcome,'insufficient_data');
    assert.equal((await requestJson({port,path:mediaBase+'/options',headers:authHeader('media-owner')})).body.data.options.length,0);
    const ownedMedia = await requestJson({port,path:mediaBase+'/stops/bridge/media',headers:authHeader('media-owner')});
    assert.equal(ownedMedia.statusCode,200);
    assert.equal(ownedMedia.body.data.media[0].license,'CC BY 4.0');
    assert.match(ownedMedia.body.data.media[0].attribution,/P\. Hughes/);
    assert.equal((await requestJson({port,path:mediaBase+'/stops/bridge/media',headers:authHeader('user-b')})).statusCode,404);
    const mediaOption = await requestJson({port,method:'POST',path:mediaBase+'/options',headers:authHeader('media-owner'),body:{title:'Media snapshot'}});
    assert.equal((await requestJson({port,path:mediaBase+`/stops/bridge/media?optionId=${mediaOption.body.data.option.optionId}`,headers:authHeader('media-owner')})).body.data.media.length,1);
    assert.equal((await requestJson({port,method:'DELETE',path:mediaBase,headers:authHeader('media-owner')})).statusCode,200);
    assert.equal((await requestJson({ port, path: graphPath })).statusCode, 401);
    assert.equal((await requestJson({ port, path: graphPath, headers: authHeader('user-b') })).statusCode, 404);
    const ownGraph = await requestJson({ port, path: graphPath, headers: authHeader('user-a') });
    assert.equal(ownGraph.statusCode, 200);
    assert.equal(ownGraph.body.data.graph.nodes[0].label, 'Hai ngày ở Đà Nẵng');
    const explainPath = `/api/v2/trips/${tripId}/explain`;
    assert.equal((await requestJson({ port, method: 'POST', path: explainPath, body: {} })).statusCode, 401);
    assert.equal((await requestJson({ port, method: 'POST', path: explainPath, headers: authHeader('user-b'), body: {} })).statusCode, 404);
    const ownExplanation = await requestJson({ port, method: 'POST', path: explainPath, headers: authHeader('user-a'), body: {} });
    assert.equal(ownExplanation.body.data.explanation.method, 'structured_retrieval');
    const optionsPath = `/api/v2/trips/${tripId}/options`;
    assert.equal((await requestJson({ port, method: 'POST', path: optionsPath, headers: authHeader('user-b'), body: { title: 'Không được phép' } })).statusCode, 404);
    const savedOption = await requestJson({ port, method: 'POST', path: optionsPath, headers: authHeader('user-a'), body: { title: 'Phương án A' } });
    assert.equal(savedOption.statusCode, 201);
    const assessPath = `${optionsPath}/${savedOption.body.data.option.optionId}/assess`;
    assert.equal((await requestJson({ port, method: 'POST', path: assessPath, body: {} })).statusCode, 401);
    assert.equal((await requestJson({ port, method: 'POST', path: assessPath, headers: authHeader('user-b'), body: {} })).statusCode, 404);
    assert.equal((await requestJson({ port, path: optionsPath, headers: authHeader('user-a') })).body.data.options.length, 1);
    const optionGraphPath = `${graphPath}?optionId=${savedOption.body.data.option.optionId}`;
    assert.equal((await requestJson({ port, path: optionGraphPath, headers: authHeader('user-b') })).statusCode, 404);
    const optionGraph = await requestJson({ port, path: optionGraphPath, headers: authHeader('user-a') });
    assert.equal(optionGraph.statusCode, 200);
    assert.equal(optionGraph.body.data.graph.option.title, 'Phương án A');
    const optionExplanation = await requestJson({ port, method: 'POST', path: explainPath, headers: authHeader('user-a'), body: { optionId: savedOption.body.data.option.optionId, question: 'Có bao nhiêu điểm dừng?' } });
    assert.equal(optionExplanation.statusCode, 200);
    assert.equal((await requestJson({ port, method: 'POST', path: explainPath, headers: authHeader('user-b'), body: { optionId: savedOption.body.data.option.optionId } })).statusCode, 404);
    assert.equal((await requestJson({ port, path: `${graphPath}?optionId=not-found`, headers: authHeader('user-a') })).statusCode, 404);
    const syntheticPayload = savedTripPayload('Kiểm thử phương án');
    syntheticPayload.preview.stops = [108, 108.02, 108.01, 108.03].map((lon, index) => ({ stopId: `synthetic-${index}`, dayNumber: 1, order: index + 1, poi: { name: `Điểm ${index + 1}`, location: { lat: 16, lon } } }));
    const syntheticTrip = await requestJson({ port, method: 'POST', path: '/api/v2/trips', headers: authHeader('user-a'), body: syntheticPayload });
    const optimizePath = `/api/v2/trips/${syntheticTrip.body.data.trip.tripId}/options/optimize`;
    assert.equal((await requestJson({ port, method: 'POST', path: optimizePath, headers: authHeader('user-b'), body: {} })).statusCode, 404);
    const optimized = await requestJson({ port, method: 'POST', path: optimizePath, headers: authHeader('user-a'), body: {} });
    assert.equal(optimized.statusCode, 201);
    assert.equal(optimized.body.data.option.needsReplan, true);
    assert.ok(optimized.body.data.option.preview.optimization.proposedMeters < optimized.body.data.option.preview.optimization.originalMeters);
    assert.equal((await requestJson({ port, method: 'DELETE', path: `/api/v2/trips/${syntheticTrip.body.data.trip.tripId}`, headers: authHeader('user-a') })).statusCode, 200);

    const ownList = await requestJson({
      port,
      path: '/api/v2/trips',
      headers: authHeader('user-a'),
    });
    assert.equal(ownList.statusCode, 200);
    assert.equal(ownList.body.data.trips.length, 1);
    assert.equal(ownList.body.data.trips[0].tripId, tripId);

    const ownGet = await requestJson({
      port,
      path: `/api/v2/trips/${tripId}`,
      headers: authHeader('user-a'),
    });
    assert.equal(ownGet.statusCode, 200);
    assert.equal(ownGet.body.data.trip.tripId, tripId);

    const userBGet = await requestJson({
      port,
      path: `/api/v2/trips/${tripId}`,
      headers: authHeader('user-b'),
    });
    assert.equal(userBGet.statusCode, 404);

    const userBPatch = await requestJson({
      port,
      method: 'PATCH',
      path: `/api/v2/trips/${tripId}`,
      headers: authHeader('user-b'),
      body: { title: 'Không được sửa' },
    });
    assert.equal(userBPatch.statusCode, 404);

    const updated = await requestJson({
      port,
      method: 'PATCH',
      path: `/api/v2/trips/${tripId}`,
      headers: authHeader('user-a'),
      body: { ...savedTripPayload('Lịch trình đã cập nhật'), excludedPoiIds: ['google_maps_1'] },
    });
    assert.equal(updated.statusCode, 200);
    assert.equal(updated.body.data.trip.title, 'Lịch trình đã cập nhật');
    assert.deepEqual(updated.body.data.trip.excludedPoiIds, ['google_maps_1']);
    const staleAssessment = await requestJson({ port, method: 'POST', path: assessPath, headers: authHeader('user-a'), body: {} });
    assert.equal(staleAssessment.statusCode, 409);

    const userBDelete = await requestJson({
      port,
      method: 'DELETE',
      path: `/api/v2/trips/${tripId}`,
      headers: authHeader('user-b'),
    });
    assert.equal(userBDelete.statusCode, 404);

    const deleted = await requestJson({
      port,
      method: 'DELETE',
      path: `/api/v2/trips/${tripId}`,
      headers: authHeader('user-a'),
    });
    assert.equal(deleted.statusCode, 200);
    assert.equal(deleted.body.data.deleted, true);

    const afterDelete = await requestJson({
      port,
      path: '/api/v2/trips',
      headers: authHeader('user-a'),
    });
    assert.equal(afterDelete.statusCode, 200);
    assert.equal(afterDelete.body.data.total, 0);

    const recommendation = await requestJson({
      port,
      method: 'POST',
      path: '/api/v2/recommendations',
      body: {
        cityId: DEFAULT_CITY_ID,
        query: 'quan cafe yen tinh',
        limit: 3,
      },
    });
    assert.equal(recommendation.statusCode, 200);
    assert.ok(recommendation.body.data.recommendations.length > 0);
  } finally {
    await stopServer(child);
  }
});
