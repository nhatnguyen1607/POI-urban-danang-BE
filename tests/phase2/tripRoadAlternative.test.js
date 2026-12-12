const test = require('node:test');
const assert = require('node:assert/strict');
const { buildRoadAlternative } = require('../../src/modules/travelerApiV2/tripRoadAlternative');
const stop = (id, order, lon) => ({ stopId:id, dayNumber:1, order, durationMinutes:60, poi:{ location:{ lat:16, lon } } });
test('road optimizer follows directed travel time rather than geographic distance', async () => {
  const trip = { transport:'car', dayCount:1, dailyWindow:{ start:'09:00', end:'16:00' }, request:{ startLocation:{ lat:16, lon:108 } }, preview:{ stops:[stop('a',1,108.01),stop('b',2,108.02)], days:[{ dayNumber:1 }] } };
  const table = async () => ({ durations:[[0,100,10],[100,0,100],[10,10,0]], distances:[[0,1000,2000],[1000,0,1000],[2000,3000,0]] });
  const result = await buildRoadAlternative(trip, table);
  assert.deepEqual(result.preview.stops.map(s => s.stopId), ['b','a']);
  assert.equal(result.preview.optimization.method, 'osrm-driving-duration');
  assert.equal(result.preview.stops[0].arrivalTime, null);
  assert.equal(trip.preview.stops[0].stopId, 'a');
});
test('road optimizer rejects infeasible windows, invalid tables and unsupported modes', async () => {
  const trip = { transport:'car', dailyWindow:{ start:'09:00', end:'10:00' }, request:{ startLocation:{ lat:16, lon:108 } }, preview:{ stops:[stop('a',1,108.01),stop('b',2,108.02)], days:[] } };
  const matrix = [[0,10,10],[10,0,10],[10,10,0]];
  assert.equal((await buildRoadAlternative(trip, async () => ({ durations:matrix, distances:matrix }))).error, 'WINDOW_CONFLICT');
  assert.equal((await buildRoadAlternative(trip, async () => ({ durations:[], distances:[] }))).error, 'ROUTE_UNAVAILABLE');
  trip.transport = 'walk';
  assert.equal((await buildRoadAlternative(trip)).error, 'UNSUPPORTED_TRANSPORT');
});
