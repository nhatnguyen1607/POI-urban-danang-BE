// Local-only visual fixture: memory store, synthetic data, no Firebase or network writes.
process.env.NODE_ENV = 'test';
process.env.URBANAGENT_SAVED_TRIPS_STORE = 'memory';
process.env.URBANAGENT_TRIP_GRAPH_ENABLED ||= 'true';
process.env.DISABLE_DEV_AUTH_FALLBACK = 'false';
process.env.URBANAGENT_CORS_ALLOWED_ORIGINS = 'http://127.0.0.1:15173,http://127.0.0.1:15174';
global.fetch = async url => {
  const text = String(url);
  if (!text.startsWith('https://router.project-osrm.org/')) throw new Error('Visual fixture blocks network');
  if (text.includes('/table/')) {
    const points = text.split('/driving/')[1].split('?')[0].split(';').map(point => point.split(',').map(Number));
    const values = points.map(a => points.map(b => Math.round(Math.hypot(a[0]-b[0],a[1]-b[1])*100000)));
    return { ok:true, json:async () => ({code:'Ok',durations:values,distances:values}) };
  }
  return { ok:true, text:async () => JSON.stringify({ code:'Ok', routes:[{ distance:1000, duration:600, geometry:{type:'LineString',coordinates:[[108,16],[108.01,16.01]]}, legs:[{steps:[]}] }] }) };
};
const { app } = require('../../src/server');
const { createSavedTrip } = require('../../src/modules/travelerApiV2/savedTrips');
const { saveOption } = require('../../src/modules/travelerApiV2/tripOptions');
async function main() {
  const stops = ['Cầu Rồng','Biển Mỹ Khê','Bảo tàng Chăm'].map((name,i) => ({stopId:`s${i}`,order:i+1,dayNumber:i ? 2 : 1,durationMinutes:60,arrivalTime:null,departureTime:null,poi:{id:`synthetic${i}`,name,location:{lat:16.061+i*.01,lon:108.227+i*.01}},travelFromPrevious:{distanceKnown:false,travelTimeKnown:false},warnings:[]}));
  const preview = { cityId:'da-nang',dayCount:2,stops,days:[{dayNumber:1,stops:['s0'],stopCount:1},{dayNumber:2,stops:['s1','s2'],stopCount:2}],warnings:[],routeSummary:{},feasibilityStatus:'UNKNOWN' };
  const trip = await createSavedTrip({ownerId:'local-dev-user',payload:{title:'Chuyến đi thử nghiệm',cityId:'da-nang',transport:'car',dayCount:2,dailyWindow:{start:'09:00',end:'18:00'},request:{startLocation:{lat:16.04,lon:108.04}},preview}});
  await saveOption('local-dev-user',trip.tripId,'Phương án thử nghiệm');
  const eligibleStops = [16.061,16.091,16.071,16.081].map((lat,i) => ({stopId:`test-${i}`,order:i+1,dayNumber:1,durationMinutes:30,poi:{id:`test-poi-${i}`,name:`Điểm thử ${i+1}`,location:{lat,lon:108.227}},warnings:[]}));
  await createSavedTrip({ownerId:'local-dev-user',payload:{title:'Kiểm thử tối ưu – dữ liệu giả',cityId:'da-nang',transport:'car',dayCount:1,dailyWindow:{start:'09:00',end:'20:00'},preview:{stops:eligibleStops,days:[{dayNumber:1,stops:eligibleStops.map(s=>s.stopId)}],warnings:[]}}});
  app.listen(Number(process.env.VISUAL_FIXTURE_PORT) || 17860,'127.0.0.1',() => console.log('Visual fixture ready'));
}
main().catch(error => { console.error(error.message); process.exitCode=1; });
