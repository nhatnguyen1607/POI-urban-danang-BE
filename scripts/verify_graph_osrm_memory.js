// Synthetic end-to-end test; explicitly isolated from Firebase, with real OSRM only.
process.env.NODE_ENV = 'test';
process.env.URBANAGENT_SAVED_TRIPS_STORE = 'memory';
process.env.URBANAGENT_TRIP_GRAPH_ENABLED = 'true';
process.env.DISABLE_DEV_AUTH_FALLBACK = 'false';
const assert = require('node:assert/strict');
const { app } = require('../src/server');
async function main() {
  if (!process.argv.includes('--live-osrm')) throw new Error('Pass --live-osrm to run with synthetic coordinates.');
  const server = await new Promise(resolve => { const s = app.listen(0,'127.0.0.1',() => resolve(s)); });
  const base = `http://127.0.0.1:${server.address().port}/api/v2`;
  let tripId;
  async function request(method,path,body) {
    const response = await fetch(base+path,{method,headers:{authorization:'Bearer test-local-token','content-type':'application/json'},...(body ? {body:JSON.stringify(body)} : {})});
    const json = await response.json();
    if (!response.ok) throw new Error(`HTTP_${response.status}_${json.error?.code || json.error || 'UNKNOWN'}`);
    return json.data;
  }
  try {
    const locations = [[16.061,108.228],[16.067,108.213]];
    const stops = locations.map(([lat,lon],i) => ({stopId:`stop-${i}`,order:i+1,dayNumber:1,durationMinutes:60,poi:{name:`Synthetic ${i}`,location:{lat,lon}},warnings:[]}));
    const created = await request('POST','/trips',{transport:'car',dayCount:1,dailyWindow:{start:'09:00',end:'18:00'},request:{startLocation:{lat:16.0544,lon:108.2022}},preview:{stops,days:[{dayNumber:1,stops:stops.map(s=>s.stopId)}],warnings:[]}});
    tripId = created.trip.tripId;
    const option = (await request('POST',`/trips/${tripId}/options`,{title:'Synthetic option'})).option;
    const assessment = (await request('POST',`/trips/${tripId}/options/${option.optionId}/assess`,{})).assessment;
    assert.equal(assessment.canApply,true);
    const applied = await request('POST',`/trips/${tripId}/options/${option.optionId}/apply`,{reviewToken:assessment.reviewToken,acknowledgeUnknownHours:true});
    assert.deepEqual(applied.trip.preview.stops.map(s=>s.stopId),stops.map(s=>s.stopId));
    assert.equal(applied.trip.preview.stops.every(s => s.travelFromPrevious.distanceKnown),true);
    assert.equal((await request('GET',`/trips/${tripId}/options`)).options.length,2);
    console.log('Real OSRM + synthetic trip: assess, apply, order and backup PASS');
  } finally {
    if (tripId) await request('DELETE',`/trips/${tripId}`).catch(() => {});
    await new Promise(resolve => server.close(resolve));
  }
}
main().catch(error => {console.error(error.message);process.exitCode=1;});
