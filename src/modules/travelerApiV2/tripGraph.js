// A bounded projection of the saved snapshot; this is not a separate source of truth.
function buildTripGraph(trip) {
  const nodes = [{ id: 'trip', type: 'trip', label: trip.title }];
  const edges = [];
  const stops = Array.isArray(trip.preview?.stops) ? trip.preview.stops : (Array.isArray(trip.itinerary) ? trip.itinerary : []);
  const days = new Map();
  const previousByDay = new Map();
  const orderedStops = stops.slice(0, 100).map((stop, index) => ({ stop, index })).filter(item => item.stop && typeof item.stop === 'object').sort((a, b) => (Number(a.stop.dayNumber) || 1) - (Number(b.stop.dayNumber) || 1) || (Number(a.stop.order) || a.index + 1) - (Number(b.stop.order) || b.index + 1));
  for (const { index, stop } of orderedStops) {
    if (!stop || typeof stop !== 'object') continue;
    const day = Number(stop.dayNumber) || 1;
    const dayId = `day:${day}`;
    if (!days.has(dayId)) {
      days.set(dayId, true);
      nodes.push({ id: dayId, type: 'day', label: `Ngày ${day}` });
      edges.push({ source: 'trip', target: dayId, relation: 'HAS_DAY' });
    }
    const stopId = `stop:${index}`;
    const poi = stop.poi || stop.poiSnapshot || {};
    nodes.push({ id: stopId, type: 'stop', stopId: stop.stopId || null, poiId: poi.globalId || poi.id || stop.poiId || null, dayNumber: day, order: stop.order || index + 1, label: String(poi.name || poi.title || 'Điểm dừng'), poi: { name: poi.name || poi.title || 'Điểm dừng', location: poi.location || { lat: poi.lat ?? null, lon: poi.lon ?? poi.lng ?? null }, address: poi.address || null, category: poi.category || null }, arrivalTime: stop.arrivalTime || null, departureTime: stop.departureTime || null, reason: stop.reason || null, warnings: Array.isArray(stop.warnings) ? stop.warnings : [], travel: stop.travelFromPrevious || null });
    edges.push({ source: dayId, target: stopId, relation: 'HAS_STOP' });
    const previous = previousByDay.get(dayId);
    if (previous) edges.push({ source: previous, target: stopId, relation: 'NEXT', travel: stop.travelFromPrevious || null });
    previousByDay.set(dayId, stopId);
  }
  return { schemaVersion: '1', cityId: trip.cityId, updatedAt: trip.updatedAt, needsReplan: trip.needsReplan, nodes, edges, truncated: stops.length > 100 };
}

module.exports = { buildTripGraph };
