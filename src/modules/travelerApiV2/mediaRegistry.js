// Curated independently from canonical POIs. See COMMONS_MEDIA_DECISION.md.
const approvedMedia = [{
  id: 'commons-dragon-bridge-hughes', poiId: 'wikidata:Q5305270',
  visibility: 'public', moderationStatus: 'approved', matchStatus: 'verified',
  provider: 'Wikimedia Commons', license: 'CC BY 4.0',
  licenseUrl: 'https://creativecommons.org/licenses/by/4.0/',
  attribution: 'P. Hughes · Da Nang - Dragon Bridge.jpg',
  url: 'https://upload.wikimedia.org/wikipedia/commons/0/07/Da_Nang_-_Dragon_Bridge.jpg',
  sourceUrl: 'https://commons.wikimedia.org/w/index.php?title=File:Da_Nang_-_Dragon_Bridge.jpg&oldid=1270856110',
  capturedAt: '2015', verifiedAt: '2026-11-18', changes: 'Không chỉnh sửa ảnh gốc',
}];
function getMediaForSavedStop(stop) {
  const poi = stop?.poi || stop?.poiSnapshot || {};
  const name = String(poi.name || poi.title || '').normalize('NFC').trim().toLocaleLowerCase('vi');
  const lat = poi.location?.lat ?? poi.lat, lon = poi.location?.lon ?? poi.lon ?? poi.lng;
  // Reviewed landmark identity: exact alias AND coordinates in bridge envelope.
  if (!['cầu rồng', 'dragon bridge', 'dragon river bridge'].includes(name)
    || typeof lat !== 'number' || typeof lon !== 'number'
    || lat < 16.058 || lat > 16.063 || lon < 108.221 || lon > 108.231) return [];
  return getApprovedPoiMedia('wikidata:Q5305270');
}
function getApprovedPoiMedia(poiId, records = approvedMedia) {
  return records.filter(item => item.poiId === poiId && item.visibility === 'public' && item.moderationStatus === 'approved' && item.matchStatus === 'verified' && item.license && item.attribution && item.provider && /^https:\/\//i.test(item.url || '') && /^https:\/\//i.test(item.sourceUrl || ''))
    .slice(0, 30).map(({ id, url, sourceUrl, provider, license, licenseUrl, attribution, capturedAt, verifiedAt, changes }) => ({ id, url, sourceUrl, provider, license, licenseUrl, attribution, changes, capturedAt: capturedAt || null, verifiedAt: verifiedAt || null }));
}
module.exports = { getApprovedPoiMedia, getMediaForSavedStop };
