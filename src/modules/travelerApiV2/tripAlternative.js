const { haversineMeters, isValidCoordinate } = require('./tripPreviewTravelPolicy');

function point(stop) {
  const poi = stop.poi || stop.poiSnapshot;
  const location = poi?.location || poi || {};
  const numeric = value => typeof value === 'number' ? value : typeof value === 'string' && value.trim() ? Number(value) : null;
  return { lat: numeric(location.lat), lon: numeric(location.lon ?? location.lng) };
}
function length(stops, origin = null) {
  let total = origin ? haversineMeters(origin, point(stops[0])) : 0;
  for (let i = 1; i < stops.length; i += 1) total += haversineMeters(point(stops[i - 1]), point(stops[i]));
  return total;
}
function bestOrder(stops, origin = null) {
  let best = stops;
  let bestDistance = length(stops, origin);
  function visit(prefix, remaining) {
    if (!remaining.length) {
      const distance = length(prefix, origin);
      if (distance + 1 < bestDistance) { best = prefix; bestDistance = distance; }
      return;
    }
    for (let i = 0; i < remaining.length; i += 1) visit([...prefix, remaining[i]], remaining.filter((_, j) => i !== j));
  }
  if (origin) visit([], stops); else visit([stops[0]], stops.slice(1));
  return { stops: best, originalMeters: length(stops, origin), proposedMeters: bestDistance };
}

function buildDistanceAlternative(trip) {
  const preview = trip.preview;
  if (!preview || !Array.isArray(preview.stops) || !preview.stops.length || trip.needsReplan) return { error: 'TRIP_NOT_READY' };
  const grouped = new Map();
  const stopIds = new Set();
  for (const stop of preview.stops) {
    if (!stop || !Number.isInteger(Number(stop.dayNumber)) || Number(stop.dayNumber) < 1 || Number(stop.dayNumber) > 7 || !Number.isInteger(Number(stop.order)) || Number(stop.order) < 1 || typeof stop.stopId !== 'string' || !stop.stopId.trim() || stopIds.has(stop.stopId)) return { error: 'INVALID_STOPS' };
    stopIds.add(stop.stopId);
    const day = Number(stop.dayNumber);
    if (!grouped.has(day)) grouped.set(day, []);
    grouped.get(day).push(stop);
  }
  const days = [...grouped.entries()].sort((a, b) => a[0] - b[0]);
  let before = 0; let after = 0; let improvedDays = 0; let originUsed = false;
  const originCandidate = point({ poi: { location: trip.request?.startLocation || {} } });
  const origin = isValidCoordinate(originCandidate) ? originCandidate : null;
  let daysEligible = 0;
  const reordered = [];
  const skippedDays = [];
  for (const [day, dayStops] of days) {
    const sorted = [...dayStops].sort((a, b) => Number(a.order) - Number(b.order));
    if (new Set(sorted.map(stop => Number(stop.order))).size !== sorted.length) return { error: 'INVALID_STOPS' };
    if (sorted.length < (day === 1 && origin ? 2 : 3) || sorted.length > 8 || !sorted.every(stop => isValidCoordinate(point(stop)))) {
      skippedDays.push(day); reordered.push(...sorted); continue;
    }
    daysEligible++;
    const result = bestOrder(sorted, day === 1 ? origin : null);
    if (day === 1 && origin) originUsed = true;
    before += result.originalMeters; after += result.proposedMeters;
    if (result.proposedMeters + 1 < result.originalMeters) improvedDays += 1;
    reordered.push(...result.stops);
  }
  if (!improvedDays) return { error: 'NO_IMPROVEMENT', skippedDays, eligibleDays: daysEligible };
  const stops = reordered.map((stop, index) => ({ ...stop, order: index + 1, arrivalTime: null, departureTime: null,
    travelFromPrevious: { distanceMeters: null, travelDurationMinutes: null, distanceKnown: false, travelTimeKnown: false, calculationSource: 'replan_required' },
    warnings: [...new Set([...(Array.isArray(stop.warnings) ? stop.warnings : []), 'REPLAN_REQUIRED'])] }));
  const publicDays = (Array.isArray(preview.days) ? preview.days : []).map(day => ({ ...day, stops: stops.filter(stop => Number(stop.dayNumber) === Number(day.dayNumber)).map(stop => stop.stopId), feasibilityStatus: 'UNKNOWN' }));
  return { preview: { ...preview, stops, days: publicDays, feasibilityStatus: 'UNKNOWN', routeSummary: { totalDistanceKm: null, totalTravelMinutes: null, status: 'unknown' }, warnings: [...(Array.isArray(preview.warnings) ? preview.warnings : []), { code: 'REPLAN_REQUIRED', message: 'Cần kiểm tra lại giờ mở cửa, thời gian và tuyến thực tế.' }], optimization: { method: 'straight-line-exhaustive', originUsed, originalMeters: Math.round(before), proposedMeters: Math.round(after), improvedDays, skippedDays, requiresReplan: true } } };
}
module.exports = { buildDistanceAlternative };
