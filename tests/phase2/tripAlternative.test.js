const test = require('node:test');
const assert = require('node:assert/strict');
const { buildDistanceAlternative } = require('../../src/modules/travelerApiV2/tripAlternative');
function stop(id, order, lon, dayNumber = 1) { return { stopId: id, order, dayNumber, poi: { location: { lat: 16, lon } }, arrivalTime: '09:00', departureTime: '10:00' }; }
test('alternative improves within each day and invalidates stale timing', () => {
  const original = [stop('a', 1, 108), stop('b', 2, 108.02), stop('c', 3, 108.01), stop('d', 4, 108.03), stop('e', 5, 108.1, 2)];
  const trip = { preview: { stops: original, days: [{ dayNumber: 1, stops: ['a', 'b', 'c', 'd'] }, { dayNumber: 2, stops: ['e'] }] } };
  const result = buildDistanceAlternative(trip);
  assert.deepEqual(result.preview.stops.map(s => s.stopId), ['a', 'c', 'b', 'd', 'e']);
  assert.ok(result.preview.optimization.proposedMeters < result.preview.optimization.originalMeters);
  assert.deepEqual(result.preview.optimization.skippedDays, [2]);
  assert.equal(result.preview.stops[0].arrivalTime, null);
  assert.equal(result.preview.feasibilityStatus, 'UNKNOWN');
  assert.equal(original[0].arrivalTime, '09:00');
});
test('alternative does not fabricate missing coordinates or claim improvement', () => {
  assert.equal(buildDistanceAlternative({ needsReplan: true, preview: { stops: [stop('a', 1, 108)] } }).error, 'TRIP_NOT_READY');
  assert.equal(buildDistanceAlternative({ preview: { stops: [stop('a', 1, 108), stop('b', 2, null), stop('c', 3, 108.01)] } }).error, 'NO_IMPROVEMENT');
  assert.equal(buildDistanceAlternative({ preview: { stops: [stop('a', 1, 108), stop('b', 2, ''), stop('c', 3, 108.01)] } }).error, 'NO_IMPROVEMENT');
  assert.equal(buildDistanceAlternative({ preview: { stops: [stop('a', 1, 108), stop('b', 2, 108.01), stop('c', 3, 108.02)] } }).error, 'NO_IMPROVEMENT');
  assert.equal(buildDistanceAlternative({ preview: { stops: [stop('a', 1, 108), stop('a', 2, 108.02), stop('c', 3, 108.01)] } }).error, 'INVALID_STOPS');
});

test('known starting location permits a better first stop on day one', () => {
  const trip = { request: { startLocation: { lat: 16, lon: 108 } }, preview: { stops: [stop('far', 1, 108.03), stop('near', 2, 108.01)], days: [{ dayNumber: 1, stops: ['far', 'near'] }] } };
  const result = buildDistanceAlternative(trip);
  assert.deepEqual(result.preview.stops.map(s => s.stopId), ['near', 'far']);
  assert.equal(result.preview.optimization.originUsed, true);
  assert.ok(result.preview.optimization.proposedMeters < result.preview.optimization.originalMeters);
});
