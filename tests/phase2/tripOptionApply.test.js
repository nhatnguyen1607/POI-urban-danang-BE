const test = require('node:test');
const assert = require('node:assert/strict');
process.env.NODE_ENV = 'test';
process.env.URBANAGENT_SAVED_TRIPS_STORE = 'memory';
const { createSavedTrip, getSavedTrip, updateSavedTrip } = require('../../src/modules/travelerApiV2/savedTrips');
const { saveOption, listOptions, applyReviewedOption } = require('../../src/modules/travelerApiV2/tripOptions');
const { candidateForTrip, assessmentToken, makeAppliedPreview } = require('../../src/modules/travelerApiV2/tripOptionApply');
const { assessOption } = require('../../src/modules/travelerApiV2/tripOptionAssessment');
test('reviewed application preserves selected order, backs up original and rejects stale updates', async () => {
  const stops = ['a','b'].map((id,i) => ({ stopId:id, order:i+1, dayNumber:1, durationMinutes:60, poi:{name:id,location:{lat:16,lon:108+i*.01}} }));
  const trip = await createSavedTrip({ ownerId:'owner', payload:{ transport:'car', dayCount:1, dailyWindow:{start:'09:00',end:'17:00'}, request:{startLocation:{lat:16,lon:108.1}}, preview:{stops, days:[{dayNumber:1,stops:['a','b']}], warnings:[]} } });
  const option = await saveOption('owner',trip.tripId,'test');
  // A selected order may differ from the saved trip; metadata is always taken from the trip.
  const chosen = { ...option, preview:{ ...option.preview, stops:[{...stops[1],order:1},{...stops[0],order:2}] } };
  const candidate = candidateForTrip(trip,chosen);
  const assessment = await assessOption(trip,candidate,async () => [{distance:1000,duration:600}]);
  assert.equal(assessment.canApply,true);
  assert.notEqual(assessmentToken(trip,chosen,assessment),assessmentToken({...trip,updatedAt:'changed'},chosen,assessment));
  const preview = makeAppliedPreview(trip,candidate,assessment);
  assert.deepEqual(preview.stops.map(s => s.stopId),['b','a']);
  // A stored option is immutable through this API; tampered options cannot be committed.
  await assert.rejects(applyReviewedOption('owner',trip,chosen,preview), /TRIP_CHANGED/);
  const storedCandidate = candidateForTrip(trip,option);
  const originalAssessment = await assessOption(trip,storedCandidate,async () => [{distance:1000,duration:600}]);
  const result = await applyReviewedOption('owner',trip,option,makeAppliedPreview(trip,storedCandidate,originalAssessment));
  assert.equal(result.needsReplan,false);
  const options = await listOptions('owner',trip.tripId);
  assert.equal(options.length,2);
  assert.equal(options[0].sourceTripUpdatedAt,result.updatedAt);
  assert.equal(options[0].snapshotAt,trip.updatedAt);
  assert.equal((await getSavedTrip({ownerId:'other',tripId:trip.tripId})),null);
  await assert.rejects(applyReviewedOption('owner',trip,option,preview), /TRIP_CHANGED/);
  await updateSavedTrip({ownerId:'owner',tripId:trip.tripId,payload:{title:'Đã sửa'}});
});
test('candidate cannot drop a stop or move it to another day', () => {
  const trip = {preview:{stops:[{stopId:'a',dayNumber:1},{stopId:'b',dayNumber:1}]}};
  assert.throws(() => candidateForTrip(trip,{preview:{stops:[{stopId:'a',dayNumber:1,order:1}]}}),/INVALID_OPTION/);
  assert.throws(() => candidateForTrip(trip,{preview:{stops:[{stopId:'a',dayNumber:2,order:1},{stopId:'b',dayNumber:1,order:2}]}}),/INVALID_OPTION/);
});
