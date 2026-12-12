// Isolated Firebase Auth + Firestore Emulator integration; synthetic data only.
process.env.NODE_ENV = 'test';
process.env.FIREBASE_PROJECT_ID = 'demo-navigo-test';
process.env.FIREBASE_AUTH_EMULATOR_HOST = '127.0.0.1:19099';
process.env.FIRESTORE_EMULATOR_HOST = '127.0.0.1:18080';
process.env.URBANAGENT_SAVED_TRIPS_STORE = 'firestore';
process.env.DISABLE_DEV_AUTH_FALLBACK = 'true';
delete process.env.FIREBASE_SERVICE_ACCOUNT_JSON;
delete process.env.FIREBASE_SERVICE_ACCOUNT_BASE64;
delete process.env.GOOGLE_APPLICATION_CREDENTIALS;
const nativeFetch = global.fetch;
global.fetch = async (url, options) => {
  if (String(url).startsWith('https://router.project-osrm.org/')) return { ok:true, text:async () => JSON.stringify({code:'Ok',routes:[{distance:1000,duration:600,geometry:{type:'LineString',coordinates:[[108,16],[108.01,16.01]]},legs:[{steps:[]}]}]}) };
  const parsed = new URL(String(url));
  if (parsed.hostname !== '127.0.0.1' && parsed.hostname !== 'localhost') throw new Error('External network blocked in emulator test');
  return nativeFetch(url, options);
};
const assert = require('node:assert/strict');
const { app } = require('../src/server');
async function main() {
  if (!process.argv.includes('--emulator')) throw new Error('Pass --emulator to run.');
  const server = await new Promise(resolve => { const s=app.listen(0,'127.0.0.1',()=>resolve(s)); });
  const base=`http://127.0.0.1:${server.address().port}/api/v2`;
  async function signUp(name) {
    const res=await nativeFetch('http://127.0.0.1:19099/identitytoolkit.googleapis.com/v1/accounts:signUp?key=emulator-test',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({email:`${name}-${Date.now()}@example.invalid`,password:'fixture-password',returnSecureToken:true})});
    const json=await res.json(); if (!res.ok) throw new Error('EMULATOR_SIGNUP_FAILED'); return json.idToken;
  }
  async function request(method,path,token,body) {
    const res=await nativeFetch(base+path,{method,headers:{authorization:`Bearer ${token}`,'content-type':'application/json'},...(body ? {body:JSON.stringify(body)}:{})});
    return {status:res.status,body:await res.json()};
  }
  try {
    const owner=await signUp('owner'), other=await signUp('other');
    const stops=['a','b'].map((id,i)=>({stopId:id,order:i+1,dayNumber:1,durationMinutes:60,poi:{name:id,location:{lat:16+i*.01,lon:108+i*.01}},warnings:[]}));
    stops[0].poi = { name:'Cầu Rồng', location:{lat:16.061,lon:108.227} };
    const created=await request('POST','/trips',owner,{transport:'car',dayCount:1,dailyWindow:{start:'09:00',end:'17:00'},request:{startLocation:{lat:16.04,lon:108.04}},preview:{stops,days:[{dayNumber:1,stops:['a','b']}],warnings:[]}});
    assert.equal(created.status,201); const tripId=created.body.data.trip.tripId;
    const mediaPath = `/trips/${tripId}/stops/a/media`;
    assert.equal((await request('GET',mediaPath,other)).status,404);
    const media = await request('GET',mediaPath,owner);
    assert.equal(media.status,200); assert.equal(media.body.data.media[0].license,'CC BY 4.0');
    assert.equal((await request('GET',`/trips/${tripId}/graph`,other)).status,404);
    const saved=await request('POST',`/trips/${tripId}/options`,owner,{title:'Phương án thử'}); assert.equal(saved.status,201);
    const optionId=saved.body.data.option.optionId, path=`/trips/${tripId}/options/${optionId}`;
    assert.equal((await request('POST',`${path}/assess`,other,{})).status,404);
    const assessed=await request('POST',`${path}/assess`,owner,{}); assert.equal(assessed.status,200); assert.equal(assessed.body.data.assessment.canApply,true);
    const applyBody={reviewToken:assessed.body.data.assessment.reviewToken,acknowledgeUnknownHours:true};
    const parallel=await Promise.all([request('POST',`${path}/apply`,owner,applyBody),request('POST',`${path}/apply`,owner,applyBody)]);
    assert.deepEqual(parallel.map(item=>item.status).sort(),[200,409]);
    const applied=parallel.find(item=>item.status===200);
    assert.deepEqual(applied.body.data.trip.preview.stops.map(s=>s.stopId),['a','b']);
    const options=await request('GET',`/trips/${tripId}/options`,owner); assert.equal(options.body.data.options.length,2);
    assert.equal((await request('POST',`${path}/apply`,owner,{reviewToken:assessed.body.data.assessment.reviewToken,acknowledgeUnknownHours:true})).status,409);
    const backup=options.body.data.options.find(item=>item.title==='Bản trước khi áp dụng phương án');
    assert.ok(backup);
    const backupPath=`/trips/${tripId}/options/${backup.optionId}`;
    const reviewBackup=await request('POST',`${backupPath}/assess`,owner,{}); assert.equal(reviewBackup.status,200);
    const restore=await request('POST',`${backupPath}/apply`,owner,{reviewToken:reviewBackup.body.data.assessment.reviewToken,acknowledgeUnknownHours:true});
    assert.equal(restore.status,200);
    assert.equal((await request('DELETE',`/trips/${tripId}`,owner)).status,200);
    const multiStops=stops.map((stop,index)=>({ ...stop, dayNumber:index+1 }));
    const multi=await request('POST','/trips',owner,{transport:'car',dayCount:2,dailyWindow:{start:'09:00',end:'17:00'},request:{startLocation:{lat:16.04,lon:108.04}},preview:{stops:multiStops,days:[{dayNumber:1,stops:['a']},{dayNumber:2,stops:['b']}],warnings:[]}});
    assert.equal(multi.status,201); const multiId=multi.body.data.trip.tripId;
    const multiOption=await request('POST',`/trips/${multiId}/options`,owner,{title:'Hai ngày'});
    const multiPath=`/trips/${multiId}/options/${multiOption.body.data.option.optionId}`;
    const noOrigin=await request('POST',`${multiPath}/assess`,owner,{}); assert.equal(noOrigin.body.data.assessment.canApply,false);
    const multiReview=await request('POST',`${multiPath}/assess`,owner,{startAtFirstStop:true}); assert.equal(multiReview.body.data.assessment.canApply,true);
    const badApply=await request('POST',`${multiPath}/apply`,owner,{reviewToken:multiReview.body.data.assessment.reviewToken,acknowledgeUnknownHours:true}); assert.equal(badApply.status,422);
    const multiApply=await request('POST',`${multiPath}/apply`,owner,{reviewToken:multiReview.body.data.assessment.reviewToken,acknowledgeUnknownHours:true,startAtFirstStop:true});
    assert.equal(multiApply.status,200,JSON.stringify(multiApply.body));
    assert.equal(multiApply.body.data.trip.preview.stops[1].travelFromPrevious.distanceKnown,false);
    assert.equal(multiApply.body.data.trip.preview.routeSummary.totalDistanceKm,null);
    assert.equal((await request('DELETE',`/trips/${multiId}`,owner)).status,200);
    console.log('Firebase Auth + Firestore emulators: ownership, assessment, apply, backup, restore, stale conflict and cleanup PASS');
  } finally { await new Promise(resolve=>server.close(resolve)); }
}
main().catch(error=>{console.error(error.message);process.exitCode=1;});
