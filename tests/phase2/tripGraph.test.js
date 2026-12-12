const test = require('node:test');
const assert = require('node:assert/strict');
const { buildTripGraph } = require('../../src/modules/travelerApiV2/tripGraph');
const { explainTrip } = require('../../src/modules/travelerApiV2/tripExplain');
const { answerGraphQuestion, collectEvidence } = require('../../src/modules/travelerApiV2/tripGraphRag');
const { getApprovedPoiMedia } = require('../../src/modules/travelerApiV2/mediaRegistry');
const { getMediaForSavedStop } = require('../../src/modules/travelerApiV2/mediaRegistry');

test('curated landmark media rejects nearby businesses and incomplete locations', () => {
  const stop = { poi: { name: 'Cầu Rồng', location: { lat: 16.061, lon: 108.227 } } };
  const media = getMediaForSavedStop(stop);
  assert.equal(media.length, 1);
  assert.equal(media[0].license, 'CC BY 4.0');
  assert.ok(media[0].licenseUrl && media[0].verifiedAt && media[0].attribution);
  assert.equal(getMediaForSavedStop({ poi: { ...stop.poi, name: 'Dragon Bridge Rooftop' } }).length, 0);
  assert.equal(getMediaForSavedStop({ poi: { ...stop.poi, location: { lat: 15, lon: 108 } } }).length, 0);
  assert.equal(getMediaForSavedStop({ poi: { name: 'Cầu Rồng' } }).length, 0);
});

test('graph projects only saved stops and keeps warnings and missing data explicit', () => {
  const graph = buildTripGraph({ title: 'Trip', itinerary: [], preview: { stops: [
    { stopId: 'a', dayNumber: 1, order: 1, poi: { name: 'A' }, reason: 'requested', warnings: ['UNKNOWN'] },
    { stopId: 'b', dayNumber: 2, order: 2, poi: { name: 'B' } },
  ] }, needsReplan: true });
  assert.equal(graph.nodes.filter((n) => n.type === 'day').length, 2);
  assert.equal(graph.nodes.filter((n) => n.type === 'stop').length, 2);
  assert.equal(graph.nodes.find((n) => n.stopId === 'a').reason, 'requested');
  assert.equal(graph.nodes.find((n) => n.stopId === 'b').reason, null);
  assert.equal(graph.needsReplan, true);
  assert.equal(graph.edges.length, 4);
});

test('media must be approved, licensed, attributed and verified', () => {
  const base = { id: '1', poiId: 'p', visibility: 'public', moderationStatus: 'approved', matchStatus: 'verified', license: 'CC', attribution: 'Author', provider: 'Provider', url: 'https://example.com/1.jpg', sourceUrl: 'https://example.com/1' };
  assert.equal(getApprovedPoiMedia('p', [base, { ...base, id: '2', license: null }, { ...base, id: '3', matchStatus: 'nearby' }]).length, 1);
  assert.equal(getApprovedPoiMedia('other', [base]).length, 0);
});

test('AI answer accepts only retrieved citation IDs and abstains on unsupported IDs', async () => {
  const trip = { itinerary: [{ stopId: 'a', poi: { name: 'A' }, reason: 'Được chọn' }] };
  const mock = output => async (_url, options) => ({ ok: true, json: async () => ({ status: 'completed', output: [{ content: [{ type: 'output_text', text: JSON.stringify(JSON.parse(options.body).text.format.name === 'groundedness_check' ? { supported:true } : output) }] }] }) });
  const valid = await answerGraphQuestion(trip, 'Tại sao?', { apiKey: 'test', model: 'test', fetchImpl: mock({ answer: 'Được chọn.', evidence_ids: ['saved-stop:stop:0:reason'], abstained: false }) });
  assert.equal(valid.evidence.length, 1);
  await assert.rejects(() => answerGraphQuestion(trip, 'Tại sao?', { apiKey: 'test', model: 'test', fetchImpl: mock({ answer: 'Bịa', evidence_ids: ['unknown'], abstained: false }) }), /MODEL_INVALID_OUTPUT/);
});

test('Gemini adapter sends server-side credentials and validates structured citations', async () => {
  const trip = { itinerary: [{ stopId: 'a', poi: { name: 'A' }, reason: 'Đã chọn' }] };
  const fetchImpl = async (url, options) => {
    assert.match(url, /^https:\/\/generativelanguage\.googleapis\.com\/v1beta\/models\//);
    assert.equal(options.headers['x-goog-api-key'], 'test-key');
    assert.equal(JSON.parse(options.body).generationConfig.responseMimeType, 'application/json');
    const schema = JSON.parse(options.body).generationConfig.responseJsonSchema;
    return { ok: true, json: async () => ({ candidates: [{ finishReason: 'STOP', content: { parts: [{ text: JSON.stringify(schema.properties.supported ? { supported:true } : { answer: 'Đã chọn.', evidence_ids: ['saved-stop:stop:0:reason'], abstained: false }) }] } }] }) };
  };
  const result = await answerGraphQuestion(trip, 'Tại sao?', { provider: 'gemini', apiKey: 'test-key', model: 'test-model', fetchImpl });
  assert.equal(result.method, 'gemini_graph_retrieval');
  assert.equal(result.evidence.length, 1);
});

test('groundedness check abstains when a cited answer is unsupported', async () => {
  const trip = { itinerary:[{stopId:'a',poi:{name:'A'},reason:'Đã chọn'}] };
  const fetchImpl = async (_url,options) => ({ ok:true, json:async () => ({ status:'completed', output:[{content:[{type:'output_text',text:JSON.stringify(JSON.parse(options.body).text.format.name === 'groundedness_check' ? {supported:false} : {answer:'Mở cửa cả ngày.',evidence_ids:['saved-stop:stop:0:reason'],abstained:false})}]}] }) });
  const answer = await answerGraphQuestion(trip,'Giờ mở cửa?',{apiKey:'test',model:'test',fetchImpl});
  assert.equal(answer.abstained,true);
  assert.equal(answer.evidence.length,0);
});
test('model failures distinguish rate limiting and timeout without exposing provider response', async () => {
  const trip = { itinerary:[{stopId:'a',poi:{name:'A'},reason:'Đã chọn'}] };
  await assert.rejects(() => answerGraphQuestion(trip,'Tại sao?',{apiKey:'test',model:'test',fetchImpl:async()=>({ok:false,status:429})}), error => error.code === 'MODEL_RATE_LIMIT' && error.status === 503);
  for (const [status,code] of [[403,'MODEL_ACCESS_DENIED'],[404,'MODEL_NOT_FOUND'],[400,'MODEL_REQUEST_REJECTED']]) {
    await assert.rejects(() => answerGraphQuestion(trip,'Tại sao?',{apiKey:'test',model:'test',fetchImpl:async()=>({ok:false,status})}), error => error.code === code && error.status === 503);
  }
  await assert.rejects(() => answerGraphQuestion(trip,'Tại sao?',{apiKey:'test',model:'test',fetchImpl:async()=>{ throw Object.assign(new Error('sensitive internal detail'),{name:'TimeoutError'}); }}), error => error.code === 'MODEL_TIMEOUT' && !error.message.includes('sensitive'));
});

test('Gemini can abstain with an empty answer without causing an error', async () => {
  const trip = { itinerary: [{ stopId: 'a', poi: { name: 'A' }, reason: 'Đã chọn' }] };
  const fetchImpl = async () => ({ ok: true, json: async () => ({ candidates: [{ finishReason: 'STOP', content: { parts: [{ text: JSON.stringify({ answer: '', evidence_ids: [], abstained: true }) }] } }] }) });
  const result = await answerGraphQuestion(trip, 'Làm sao tối ưu?', { provider: 'gemini', apiKey: 'test-key', model: 'test-model', fetchImpl });
  assert.equal(result.abstained, true);
  assert.match(result.answer, /Chưa đủ bằng chứng/);
});

test('explanation is grounded in the saved stop and abstains on missing data', () => {
  const trip = { title: 'Trip', updatedAt: '2026-01-01', needsReplan: true, itinerary: [{ stopId: 'a', poi: { name: 'A' }, reason: 'Đã chọn', warnings: ['UNKNOWN'] }] };
  const answer = explainTrip(trip, { stopId: 'a' });
  assert.equal(answer.evidence[0].text, 'Đã chọn');
  assert.equal(answer.evidence[0].source, 'saved_trip_snapshot');
  assert.equal(answer.limitations.length, 2);
  assert.equal(explainTrip(trip, { stopId: 'missing' }), null);
  assert.equal(explainTrip({ title: 'Empty', itinerary: [] }).evidence[0].value, 0);
  assert.equal(explainTrip(trip, { question: 'Thời tiết có mưa không?' }).abstained, true);
  assert.equal(explainTrip(trip, { question: 'Có bao nhiêu địa điểm gần biển?' }).abstained, true);
  assert.equal(explainTrip(trip, { question: 'Có bao nhiêu điểm dừng?' }).evidence[0].value, 1);
});

test('graph bounds the number of stops', () => {
  const graph = buildTripGraph({ title: 'Trip', itinerary: Array.from({ length: 101 }, (_, i) => ({ stopId: String(i) })) });
  assert.equal(graph.nodes.filter((n) => n.type === 'stop').length, 100);
  assert.equal(graph.truncated, true);
});

test('graph orders same-day legs and excludes overnight connections', () => {
  const trip = { itinerary: [
    { stopId: 'b', order: 2, dayNumber: 1, poi: { name: 'B' }, travelFromPrevious: { distanceKnown: true, distanceMeters: 2000, travelTimeKnown: true, travelDurationMinutes: 10, calculationSource: 'estimate' } },
    { stopId: 'a', order: 1, dayNumber: 1, poi: { name: 'A' } },
    { stopId: 'c', order: 3, dayNumber: 2, poi: { name: 'C' } },
  ] };
  const graph = buildTripGraph(trip);
  const legs = graph.edges.filter(edge => edge.relation === 'NEXT');
  assert.equal(legs.length, 1);
  assert.equal(graph.nodes.find(n => n.id === legs[0].source).stopId, 'a');
  assert.equal(graph.nodes.find(n => n.id === legs[0].target).stopId, 'b');
  const evidence = collectEvidence(trip).find(item => item.id.startsWith('saved-leg:'));
  assert.equal(JSON.parse(evidence.text).travelDurationMinutes, 10);
  assert.equal(JSON.parse(evidence.text).estimate, true);
});

test('OSRM route evidence remains attributed as a separate historical source', () => {
  const trip = { updatedAt:'2026-01-01', itinerary:[
    {stopId:'a',order:1,dayNumber:1,poi:{name:'A'},reason:'Điểm được chọn'},
    {stopId:'b',order:2,dayNumber:1,poi:{name:'B'},travelFromPrevious:{distanceKnown:true,distanceMeters:1000,travelTimeKnown:true,travelDurationMinutes:5,calculationSource:'osrm-driving'}},
  ] };
  const evidence = collectEvidence(trip);
  assert.ok(evidence.some(e => e.source === 'saved_trip_snapshot'));
  const route = evidence.find(e => e.source === 'osrm_route_snapshot');
  assert.equal(route.sourceUrl,'https://www.openstreetmap.org/copyright');
  assert.equal(JSON.parse(route.text).estimate,true);
});

test('option evidence identifies stale snapshots and avoids claiming road routes', () => {
  const evidence = collectEvidence({ graphOption: { title: 'Phương án', sourceTripUpdatedAt: 'a', currentTripUpdatedAt: 'b' }, needsReplan: true, preview: { stops: [], optimization: { originalMeters: 1000, proposedMeters: 800, method: 'straight-line-exhaustive', improvedDays: 1, skippedDays: [] } } });
  const status = evidence.find(item => item.id === 'selected-option:status');
  const comparison = evidence.find(item => item.id === 'selected-option:optimization');
  assert.equal(JSON.parse(status.text).sourceTripChanged, true);
  assert.equal(JSON.parse(comparison.text).roadRoute, false);
  assert.equal(JSON.parse(comparison.text).openingHoursChecked, false);
});

test('retrieval includes bounded public provenance and warnings without source identifiers', () => {
  const trip = { preview: { stops: [{ poi: { name: 'A', provenance: { source: 'canonical', sourceIdentifiers: [{ value: 'private-id' }] }, attribution: 'Nguồn A' }, warnings: ['OPENING_HOURS_UNKNOWN'] }] } };
  const evidence = collectEvidence(trip).find(item => item.source === 'saved_poi_snapshot');
  assert.equal(JSON.parse(evidence.text).source, 'canonical');
  assert.equal(evidence.text.includes('private-id'), false);
});
