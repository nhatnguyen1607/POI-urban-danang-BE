// Explicit city mapping only: this must never be interpreted as a POI match.
const CITY_ENTITIES = Object.freeze({ 'da-nang':'Q25282' });
const HEADERS = { 'User-Agent':'NaviGo/1.0 (https://github.com/nhatnguyen1607/POI-urban-danang-BE)' };
const normalize = value => String(value || '').normalize('NFKC').toLocaleLowerCase('vi').replace(/\s+/g,' ').trim();
function meters(a,b) {
  const rad = Math.PI/180, dlat = (a.lat-b.lat)*rad, dlon = (a.lon-b.lon)*rad;
  const h = Math.sin(dlat/2)**2 + Math.cos(a.lat*rad)*Math.cos(b.lat*rad)*Math.sin(dlon/2)**2;
  return 12742000*Math.asin(Math.sqrt(Math.min(1,h)));
}
async function fetchPoiEvidence(trip, fetchImpl = fetch) {
  const source = Array.isArray(trip.preview?.stops) ? trip.preview.stops : Array.isArray(trip.itinerary) ? trip.itinerary : [];
  const stops = source.filter(s => typeof s?.stopId === 'string' && typeof s?.poi?.name === 'string' && s.poi.name.trim().length >= 3 && s.poi.name.length <= 120 && Number.isFinite(s.poi.location?.lat) && Math.abs(s.poi.location.lat) <= 90 && Number.isFinite(s.poi.location?.lon) && Math.abs(s.poi.location.lon) <= 180).slice(0,2);
  const results = await Promise.all(stops.map(async stop => {
    try {
      const searchUrl = `https://www.wikidata.org/w/api.php?action=wbsearchentities&search=${encodeURIComponent(stop.poi.name)}&language=vi&uselang=vi&type=item&limit=6&format=json`;
      const searchResponse = await fetchImpl(searchUrl,{headers:HEADERS,signal:AbortSignal.timeout(4000)});
      if (!searchResponse.ok) return null;
      const candidates = ((await searchResponse.json())?.search || []).filter(item => /^Q[1-9]\d{0,11}$/.test(item.id || '') && normalize(item.label) === normalize(stop.poi.name)).slice(0,6);
      if (!candidates.length) return null;
      const ids = candidates.map(item => item.id).join('|');
      const detailUrl = `https://www.wikidata.org/w/api.php?action=wbgetentities&ids=${encodeURIComponent(ids)}&props=claims%7Clabels%7Cdescriptions%7Cinfo&languages=vi%7Cen&format=json`;
      const detailResponse = await fetchImpl(detailUrl,{headers:HEADERS,signal:AbortSignal.timeout(4000)});
      if (!detailResponse.ok) return null;
      const entities = (await detailResponse.json())?.entities || {};
      const matches = candidates.flatMap(item => {
        const entity = entities[item.id];
        if (!entity || entity.id !== item.id || entity.missing !== undefined) return [];
        const points = (entity.claims?.P625 || []).filter(claim => claim.rank !== 'deprecated').map(claim => claim.mainsnak?.datavalue?.value).filter(p => p && (p.globe === 'http://www.wikidata.org/entity/Q2' || p.globe === 'https://www.wikidata.org/entity/Q2') && Number.isFinite(p.latitude) && Number.isFinite(p.longitude));
        const near = points.some(p => meters({lat:p.latitude,lon:p.longitude},stop.poi.location) <= 75);
        return near ? [entity] : [];
      });
      if (matches.length !== 1) return null;
      const entity = matches[0], label = entity.labels?.vi?.value || entity.labels?.en?.value, description = entity.descriptions?.vi?.value || entity.descriptions?.en?.value;
      if (typeof label !== 'string' || normalize(label) !== normalize(stop.poi.name) || typeof description !== 'string' || !description.trim()) return null;
      return {id:`wikidata:poi:${entity.id}:${String(stop.stopId).slice(0,100)}`,label:`Địa điểm: ${label.slice(0,120)}`,text:JSON.stringify({entityType:'poi',label:label.slice(0,120),description:description.slice(0,300),match:'exact_name_within_75m',revision:Number.isSafeInteger(entity.lastrevid)?entity.lastrevid:null}),source:'wikidata_poi',sourceUrl:`https://www.wikidata.org/wiki/${entity.id}`,license:'CC0-1.0',attribution:'Wikidata, dữ liệu có cấu trúc CC0',observedAt:new Date().toISOString()};
    } catch { return null; }
  }));
  return results.filter(Boolean);
}
async function fetchCityEvidence(cityId, fetchImpl = fetch) {
  const entityId = CITY_ENTITIES[cityId];
  if (!entityId) return null;
  const url = `https://www.wikidata.org/w/api.php?action=wbgetentities&ids=${entityId}&props=labels%7Cdescriptions%7Cinfo&languages=vi%7Cen&format=json`;
  try {
    const response = await fetchImpl(url, { headers:HEADERS, signal:AbortSignal.timeout(4000) });
    if (!response.ok) return null;
    const entity = (await response.json())?.entities?.[entityId];
    if (!entity || entity.missing !== undefined || entity.id !== entityId) return null;
    const label = entity.labels?.vi?.value || entity.labels?.en?.value;
    const description = entity.descriptions?.vi?.value || entity.descriptions?.en?.value;
    if (typeof label !== 'string' || !label.trim() || typeof description !== 'string' || !description.trim()) return null;
    return { id:`wikidata:city:${entityId}`, label:`Bối cảnh thành phố: ${label.slice(0,120)}`, text:JSON.stringify({ entityType:'city', label:label.slice(0,120), description:description.slice(0,300), revision:Number.isSafeInteger(entity.lastrevid) ? entity.lastrevid : null }), source:'wikidata_city', sourceUrl:`https://www.wikidata.org/wiki/${entityId}`, license:'CC0-1.0', attribution:'Wikidata, dữ liệu có cấu trúc CC0', observedAt:new Date().toISOString() };
  } catch { return null; }
}
module.exports = { fetchCityEvidence, fetchPoiEvidence };
