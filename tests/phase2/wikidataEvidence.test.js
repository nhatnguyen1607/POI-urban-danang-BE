const test = require('node:test');
const assert = require('node:assert/strict');
const { fetchCityEvidence, fetchPoiEvidence } = require('../../src/modules/travelerApiV2/wikidataEvidence');
test('city evidence uses only explicitly mapped city entity and preserves CC0 attribution',async () => {
  let calls=0;
  const fetchImpl=async (url,options) => { calls++; assert.match(url,/ids=Q25282/); assert.ok(options.headers['User-Agent']); return {ok:true,json:async()=>({entities:{Q25282:{id:'Q25282',lastrevid:123,labels:{vi:{value:'Đà Nẵng'}},descriptions:{vi:{value:'thành phố tại Việt Nam'}}}}})}; };
  assert.equal(await fetchCityEvidence('other',fetchImpl),null); assert.equal(calls,0);
  const result=await fetchCityEvidence('da-nang',fetchImpl);
  assert.equal(result.source,'wikidata_city'); assert.equal(result.license,'CC0-1.0');
  assert.equal(result.sourceUrl,'https://www.wikidata.org/wiki/Q25282');
  assert.equal(JSON.parse(result.text).entityType,'city');
});
test('POI evidence requires one exact name and nearby earth coordinates',async()=>{
  const trip={itinerary:[{stopId:'s1',poi:{name:'Cầu Rồng',location:{lat:16.061,lon:108.228}}}]};
  const entity=(id,lat=16.061)=>({id,lastrevid:12,labels:{vi:{value:'Cầu Rồng'}},descriptions:{vi:{value:'cây cầu'}},claims:{P625:[{rank:'normal',mainsnak:{datavalue:{value:{latitude:lat,longitude:108.228,globe:'http://www.wikidata.org/entity/Q2'}}}}]}});
  const api=(entries, data)=>async url=>({ok:true,json:async()=>url.includes('wbsearchentities')?{search:entries}:{entities:data}});
  const result=await fetchPoiEvidence(trip,api([{id:'Q1',label:'Cầu Rồng'}],{Q1:entity('Q1')}));
  assert.equal(result.length,1); assert.equal(result[0].source,'wikidata_poi'); assert.equal(result[0].license,'CC0-1.0');
  assert.equal((await fetchPoiEvidence(trip,api([{id:'Q1',label:'Cầu Rồng'}],{Q1:entity('Q1',17)}))).length,0);
  assert.equal((await fetchPoiEvidence(trip,api([{id:'Q1',label:'Cầu Rồng'},{id:'Q2',label:'Cầu Rồng'}],{Q1:entity('Q1'),Q2:entity('Q2')}))).length,0);
  assert.equal((await fetchPoiEvidence(trip,api([{id:'Q1',label:'Cầu Rồng khác'}],{Q1:entity('Q1')}))).length,0);
});
test('missing, mismatched and unreachable Wikidata results are not treated as evidence',async()=>{
  assert.equal(await fetchCityEvidence('da-nang',async()=>({ok:true,json:async()=>({entities:{Q25282:{id:'Q1'}}})})),null);
  assert.equal(await fetchCityEvidence('da-nang',async()=>{throw new Error('network')}),null);
});
