const { isValidCoordinate } = require('./tripPreviewTravelPolicy');

function minutes(value) {
  if (typeof value !== 'string' || !/^([01]\d|2[0-3]):[0-5]\d$/.test(value)) return null;
  const [hour, minute] = value.split(':').map(Number);
  return hour * 60 + minute;
}
function point(value) {
  const location = value?.poi?.location || value || {};
  const numeric = input => typeof input === 'number' ? input : typeof input === 'string' && input.trim() ? Number(input) : null;
  return { lat: numeric(location.lat), lon: numeric(location.lon ?? location.lng) };
}
function time(value) {
  if (!Number.isInteger(value) || value < 0 || value >= 24 * 60) return null;
  return `${String(Math.floor(value / 60)).padStart(2, '0')}:${String(value % 60).padStart(2, '0')}`;
}

async function assessOption(trip, option, routeFetcher, { startAtFirstStop = false } = {}) {
  const stops = Array.isArray(option.preview?.stops) ? option.preview.stops : [];
  if (!stops.length || stops.length > 42) return { error: 'INVALID_OPTION' };
  if (!['car', 'motorbike', 'taxi'].includes(trip.transport)) return { error: 'UNSUPPORTED_TRANSPORT' };
  const warnings = ['Tuyến OSRM là dữ liệu đường bộ tham khảo, không xác nhận giao thông hoặc cấm đường theo thời gian thực.', 'Giờ mở cửa chưa được xác minh.'];
  if (trip.transport === 'motorbike') warnings.push('Tuyến lái xe chỉ là tham khảo cho xe máy, chưa xác minh đường cấm xe máy.');
  const byDay = new Map();
  const stopIds = new Set();
  const orders = new Set();
  for (const stop of stops) {
    const day = Number(stop.dayNumber);
    const order = Number(stop.order);
    if (!Number.isInteger(day) || day < 1 || day > Math.min(Number(trip.dayCount) || 7, 7) || !Number.isInteger(order) || order < 1 || typeof stop.stopId !== 'string' || !stop.stopId.trim() || stopIds.has(stop.stopId) || orders.has(`${day}:${order}`)) return { error: 'INVALID_OPTION' };
    if (!isValidCoordinate(point(stop))) return { error: 'MISSING_COORDINATES' };
    stopIds.add(stop.stopId);
    orders.add(`${day}:${order}`);
    if (!byDay.has(day)) byDay.set(day, []);
    byDay.get(day).push(stop);
  }
  const legs = [];
  const days = [];
  const schedule = [];
  // Collect each road leg before computing times. The provider guard remains the
  // global limit; this smaller per-request limit avoids 42 serial network calls.
  const jobs = [];
  for (const [dayNumber, dayStops] of byDay) {
    dayStops.sort((a, b) => Number(a.order) - Number(b.order));
    let previous = dayNumber === 1 && isValidCoordinate(point(trip.request?.startLocation)) ? point(trip.request.startLocation) : null;
    for (const stop of dayStops) {
      const duration = Number(stop.durationMinutes);
      if (!Number.isInteger(duration) || duration < 15 || duration > 480) return { error: 'INVALID_DURATION' };
      if (previous) jobs.push({ previous, stop, dayNumber });
      previous = point(stop);
    }
  }
  let nextJob = 0;
  let failed = false;
  const results = new Map();
  async function worker() {
    while (!failed && nextJob < jobs.length) {
      const job = jobs[nextJob++];
      try {
        const destination = point(job.stop);
        const route = (await routeFetcher(job.previous.lat, job.previous.lon, destination.lat, destination.lon))?.[0];
        if (!route || !Number.isFinite(route.distance) || route.distance < 0 || !Number.isFinite(route.duration) || route.duration < 0) { failed = true; return; }
        results.set(job.stop.stopId, route);
      } catch { failed = true; return; }
    }
  }
  await Promise.all(Array.from({ length: Math.min(3, jobs.length) }, () => worker()));
  if (failed) return { error: 'ROUTE_UNAVAILABLE' };
  for (const [dayNumber, dayStops] of [...byDay.entries()].sort((a, b) => a[0] - b[0])) {
    const dayWindow = (trip.dayWindows || []).find(item => Number(item.dayNumber) === dayNumber) || trip.dailyWindow || {};
    const start = minutes(dayWindow.startTime || dayWindow.start);
    const end = minutes(dayWindow.endTime || dayWindow.end);
    let cursor = start;
    let previous = dayNumber === 1 && isValidCoordinate(point(trip.request?.startLocation)) ? point(trip.request.startLocation) : null;
    const assumedStart = !previous && startAtFirstStop;
    let complete = start !== null && end !== null && end > start && (previous !== null || assumedStart);
    for (const stop of dayStops) {
      const duration = Number(stop.durationMinutes);
      if (previous) {
        const route = results.get(stop.stopId);
        legs.push({ toStopId: stop.stopId, dayNumber, distanceMeters: Math.round(route.distance), durationMinutes: Math.ceil(route.duration / 60), source: 'osrm-driving' });
        if (cursor !== null && complete) cursor += Math.ceil(route.duration / 60);
      } else {
        if (assumedStart) legs.push({ toStopId: stop.stopId, dayNumber, distanceMeters: null, durationMinutes: null, source: 'assumed-first-stop' });
        else complete = false;
      }
      const arrivalTime = complete ? time(cursor) : null;
      if (cursor !== null && complete) cursor += duration;
      schedule.push({ stopId: stop.stopId, label: String(stop.poi?.name || 'Điểm dừng').slice(0, 120), dayNumber, arrivalTime, departureTime: complete ? time(cursor) : null });
      previous = point(stop);
    }
    days.push({ dayNumber, status: !complete ? 'unknown' : cursor > end ? 'window_conflict' : 'within_window', assumedStart, stopIds: dayStops.map(stop => stop.stopId) });
  }
  if (days.some(day => day.status === 'unknown')) warnings.push('Thiếu điểm xuất phát hoặc khung giờ nên chưa thể xác nhận thời gian cả ngày.');
  if (days.some(day => day.status === 'window_conflict')) warnings.push('Một ngày vượt khung giờ đã chọn.');
  if (days.some(day => day.assumedStart)) warnings.push('Bạn chọn bắt đầu tại điểm đầu tiên ở các ngày thiếu điểm xuất phát; quãng đường và thời gian đi đến điểm đó chưa được tính.');
  const canApply = days.every(day => day.status === 'within_window') && legs.length === stops.length && schedule.every(item => item.arrivalTime && item.departureTime);
  return { checkedAt: new Date().toISOString(), routeSource: 'osrm-driving', openingHoursVerified: false, days, legs, schedule, warnings, canApply, limitations: ['Giờ mở cửa, giao thông và hạn chế phương tiện chưa được xác minh.'] };
}
module.exports = { assessOption };
