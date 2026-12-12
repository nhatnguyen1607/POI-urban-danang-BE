const crypto = require('crypto');

function candidateForTrip(trip, option) {
  const current = trip.preview?.stops, selected = option.preview?.stops;
  if (!Array.isArray(current) || !Array.isArray(selected) || !current.length || current.length !== selected.length) throw Object.assign(new Error('INVALID_OPTION'), { status:422 });
  const byId = new Map(current.map(s => [s.stopId, s]));
  if (byId.size !== current.length) throw Object.assign(new Error('INVALID_OPTION'), { status:422 });
  const ids = new Set(), positions = new Set();
  const stops = selected.map(s => {
    const original = byId.get(s.stopId), day = Number(s.dayNumber), order = Number(s.order), position = `${day}:${order}`;
    if (!original || ids.has(s.stopId) || day !== Number(original.dayNumber) || !Number.isInteger(order) || order < 1 || positions.has(position)) throw Object.assign(new Error('INVALID_OPTION'), { status:422 });
    ids.add(s.stopId); positions.add(position);
    return { ...original, order, dayNumber:day };
  }).sort((a,b) => a.dayNumber - b.dayNumber || a.order - b.order);
  return { ...option, preview:{ ...trip.preview, stops } };
}
function assessmentToken(trip, option, assessment) {
  return crypto.createHash('sha256').update(JSON.stringify({ tripId:trip.tripId, updatedAt:trip.updatedAt, optionId:option.optionId, days:assessment.days, legs:assessment.legs, schedule:assessment.schedule })).digest('hex');
}
function makeAppliedPreview(trip, candidate, assessment) {
  const times = new Map(assessment.schedule.map(s => [s.stopId,s]));
  const legs = new Map(assessment.legs.map(s => [s.toStopId,s]));
  const stops = candidate.preview.stops.map((s,index) => {
    const t = times.get(s.stopId), l = legs.get(s.stopId);
    if (!t?.arrivalTime || !t?.departureTime || !l) throw Object.assign(new Error('ASSESSMENT_INCOMPLETE'), { status:422 });
    const known = l.source === 'osrm-driving';
    return { ...s, order:index+1, arrivalTime:t.arrivalTime, departureTime:t.departureTime, travelFromPrevious:{ distanceMeters:known ? l.distanceMeters : null, distanceKm:known ? Math.round(l.distanceMeters / 10) / 100 : null, travelDurationMinutes:known ? l.durationMinutes : null, distanceKnown:known, travelTimeKnown:known, calculationSource:l.source, warnings:known ? [] : [{ code:'ORIGIN_NOT_INCLUDED', scope:'leg' }] }, warnings:[...new Set([...(Array.isArray(s.warnings) ? s.warnings.filter(w => w !== 'REPLAN_REQUIRED') : []), 'OPENING_HOURS_UNKNOWN', ...(!known ? ['ORIGIN_NOT_INCLUDED'] : [])])] };
  });
  const knownLegs = assessment.legs.filter(l => l.source === 'osrm-driving'), complete = knownLegs.length === assessment.legs.length;
  const distance = knownLegs.reduce((sum,l) => sum + l.distanceMeters,0), travel = knownLegs.reduce((sum,l) => sum+l.durationMinutes,0), stay = stops.reduce((sum,s) => sum+Number(s.durationMinutes),0);
  return { ...trip.preview, stops, days:(trip.preview.days || []).map(day => ({ ...day, stops:stops.filter(s => Number(s.dayNumber) === Number(day.dayNumber)).map(s => s.stopId), feasibilityStatus:'UNKNOWN' })), routeSummary:{ totalDistanceKm:complete ? Math.round(distance/10)/100 : null, totalTravelMinutes:complete ? travel : null, totalStayMinutes:stay, totalPlanMinutes:complete ? travel+stay : null, distanceFullyKnown:complete, travelTimeFullyKnown:complete, knownLegCount:knownLegs.length, unknownLegCount:assessment.legs.length-knownLegs.length, calculationSource:complete ? 'osrm-driving' : 'partial-osrm-driving' }, warnings:[...(trip.preview.warnings || []).filter(w => w?.code !== 'REPLAN_REQUIRED'), { code:'OPENING_HOURS_UNKNOWN', scope:'preview' }, ...(!complete ? [{code:'ORIGIN_NOT_INCLUDED',scope:'preview'}] : [])], feasibilityStatus:'UNKNOWN', persisted:true, preview:false };
}
module.exports = { candidateForTrip, assessmentToken, makeAppliedPreview };
