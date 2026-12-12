const { isValidCoordinate } = require('./tripPreviewTravelPolicy');
const { osrmGuard } = require('../../infrastructure/external/providerGuards');

function point(value) {
  const poi = value?.poi || value?.poiSnapshot;
  const p = poi?.location || poi || value || {};
  const number = v => typeof v === 'number' ? v : typeof v === 'string' && v.trim() ? Number(v) : null;
  return { lat: number(p.lat), lon: number(p.lon ?? p.lng) };
}
function clock(value) {
  if (typeof value !== 'string' || !/^([01]\d|2[0-3]):[0-5]\d$/.test(value)) return null;
  const [hour, minute] = value.split(':').map(Number);
  return hour * 60 + minute;
}
async function fetchRoadTable(points) {
  const coords = points.map(p => `${p.lon},${p.lat}`).join(';');
  return osrmGuard.execute(`table:${coords}`, async ({ signal }) => {
    const response = await fetch(`https://router.project-osrm.org/table/v1/driving/${coords}?annotations=distance,duration`, { signal });
    if (!response.ok) throw new Error('ROAD_TABLE_UNAVAILABLE');
    const data = await response.json();
    if (data.code !== 'Ok') throw new Error('ROAD_TABLE_UNAVAILABLE');
    return { distances: data.distances, durations: data.durations };
  });
}
async function buildRoadAlternative(trip, tableFetcher = fetchRoadTable) {
  if (!['car', 'taxi', 'motorbike'].includes(trip.transport)) return { error: 'UNSUPPORTED_TRANSPORT' };
  const preview = trip.preview;
  if (!preview || !Array.isArray(preview.stops) || !preview.stops.length || trip.needsReplan) return { error: 'TRIP_NOT_READY' };
  const grouped = new Map(), ids = new Set();
  for (const stop of preview.stops) {
    const day = Number(stop.dayNumber), order = Number(stop.order);
    if (!stop.stopId || ids.has(stop.stopId) || !Number.isInteger(day) || day < 1 || day > 7 || !Number.isInteger(order) || order < 1) return { error: 'INVALID_STOPS' };
    ids.add(stop.stopId);
    if (!grouped.has(day)) grouped.set(day, []);
    grouped.get(day).push(stop);
  }
  let daysEligible = 0;
  const reordered = [], skippedDays = [];
  let before = 0, after = 0, improvedDays = 0, originUsed = false;
  for (const [day, unsorted] of [...grouped.entries()].sort((a,b) => a[0]-b[0])) {
    const stops = [...unsorted].sort((a,b) => Number(a.order)-Number(b.order));
    if (new Set(stops.map(s => Number(s.order))).size !== stops.length) return { error: 'INVALID_STOPS' };
    const origin = day === 1 && isValidCoordinate(point(trip.request?.startLocation)) ? point(trip.request.startLocation) : null;
    if (stops.length < (origin ? 2 : 3) || stops.length > 8 || !stops.every(s => isValidCoordinate(point(s))) || !stops.every(s => Number.isFinite(Number(s.durationMinutes)) && Number(s.durationMinutes) >= 15 && Number(s.durationMinutes) <= 480)) { skippedDays.push(day); reordered.push(...stops); continue; }
    daysEligible++;
    const points = [...(origin ? [origin] : []), ...stops.map(point)];
    let matrix;
    try { matrix = await tableFetcher(points); } catch { return { error: 'ROUTE_UNAVAILABLE' }; }
    const n = points.length;
    if (![matrix?.distances, matrix?.durations].every(m => Array.isArray(m) && m.length === n && m.every(row => Array.isArray(row) && row.length === n && row.every(v => Number.isFinite(v) && v >= 0)))) return { error: 'ROUTE_UNAVAILABLE' };
    const offset = origin ? 1 : 0;
    const window = (trip.dayWindows || []).find(w => Number(w.dayNumber) === day) || trip.dailyWindow || {};
    const start = clock(window.startTime || window.start), end = clock(window.endTime || window.end);
    const maxTravel = start !== null && end !== null && end > start && origin ? (end - start - stops.reduce((sum,s) => sum + Number(s.durationMinutes), 0)) * 60 : null;
    const route = indices => {
      let distance = 0, duration = 0, previous = origin ? 0 : null;
      for (const i of indices) { const current = i + offset; if (previous !== null) { distance += matrix.distances[previous][current]; duration += matrix.durations[previous][current]; } previous = current; }
      return { distance, duration };
    };
    const original = stops.map((_, i) => i), originalRoute = route(original);
    let best = null, bestRoute = null;
    function visit(prefix, remaining) {
      if (!remaining.length) {
        const value = route(prefix);
        if (maxTravel !== null && value.duration > maxTravel) return;
        if (!bestRoute || value.duration < bestRoute.duration - 0.01 || (Math.abs(value.duration - bestRoute.duration) < 0.01 && value.distance < bestRoute.distance)) { best = prefix; bestRoute = value; }
        return;
      }
      remaining.forEach((item, index) => visit([...prefix,item], remaining.filter((_,i) => i !== index)));
    }
    if (origin) visit([], original); else visit([0], original.slice(1));
    if (!best) return { error: 'WINDOW_CONFLICT' };
    if (best.every((v,i) => v === i)) { skippedDays.push(day); reordered.push(...stops); continue; }
    improvedDays++; originUsed ||= Boolean(origin); before += originalRoute.distance; after += bestRoute.distance;
    reordered.push(...best.map(i => stops[i]));
  }
  if (!improvedDays) return { error: 'NO_IMPROVEMENT', skippedDays, eligibleDays: daysEligible };
  const stops = reordered.map((stop,index) => ({ ...stop, order:index+1, arrivalTime:null, departureTime:null, travelFromPrevious:{ distanceMeters:null, travelDurationMinutes:null, distanceKnown:false, travelTimeKnown:false, calculationSource:'replan_required' }, warnings:[...new Set([...(Array.isArray(stop.warnings) ? stop.warnings : []),'REPLAN_REQUIRED'])] }));
  const days = (preview.days || []).map(day => ({ ...day, stops:stops.filter(s => Number(s.dayNumber) === Number(day.dayNumber)).map(s => s.stopId), feasibilityStatus:'UNKNOWN' }));
  return { preview:{ ...preview, stops, days, feasibilityStatus:'UNKNOWN', routeSummary:{ totalDistanceKm:null, totalTravelMinutes:null, status:'unknown' }, warnings:[...(preview.warnings || []),{ code:'REPLAN_REQUIRED', message:'Cần kiểm tra lại giờ mở cửa và tuyến trước khi sử dụng.' }], optimization:{ method:'osrm-driving-duration', originUsed, originalMeters:Math.round(before), proposedMeters:Math.round(after), improvedDays, skippedDays, requiresReplan:true } } };
}
module.exports = { buildRoadAlternative, fetchRoadTable };
