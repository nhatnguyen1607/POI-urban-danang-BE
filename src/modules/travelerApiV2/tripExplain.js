const { buildTripGraph } = require('./tripGraph');

// Structured retrieval over the owner's saved snapshot. Never treats user text
// or free-form reasons as instructions, and never invents comparisons.
function explainTrip(trip, { stopId, question } = {}) {
  const graph = buildTripGraph(trip);
  const stops = graph.nodes.filter((node) => node.type === 'stop');
  const selected = stopId ? stops.find((node) => node.stopId === stopId) : null;
  if (stopId && !selected) return null;
  const normalizedQuestion = String(question || '').trim().toLocaleLowerCase('vi');
  const countQuestion = /^(?:chuyến đi (?:này )?)?(?:có )?(?:bao nhiêu|mấy) (?:điểm dừng|địa điểm)(?: (?:trong chuyến đi|tất cả))?\??$/u.test(normalizedQuestion)
    || /^how many (?:stops|places)(?: (?:are there|in (?:the|this) trip))?\??$/u.test(normalizedQuestion);
  if (normalizedQuestion && (!countQuestion || selected)) {
    return { answer: 'Chưa đủ dữ liệu hoặc chưa hỗ trợ câu hỏi này. Hãy chọn một điểm dừng để xem lý do đã lưu.', evidence: [], limitations: ['Chỉ hỗ trợ truy xuất thông tin có cấu trúc trong bản lưu, chưa hỗ trợ hỏi đáp tự do.'], method: 'structured_retrieval', abstained: true };
  }
  const evidence = [];
  if (selected?.reason) evidence.push({ id: `saved-stop:${selected.id}:reason`, kind: 'saved_reason', text: String(selected.reason).slice(0, 1200), source: 'saved_trip_snapshot', observedAt: trip.updatedAt || null });
  if (selected?.warnings?.length) evidence.push({ id: `saved-stop:${selected.id}:warnings`, kind: 'warnings', codes: selected.warnings.slice(0, 20), source: 'saved_trip_snapshot', observedAt: trip.updatedAt || null });
  if (!selected) evidence.push({ id: 'saved-trip:stop-count', kind: 'stop_count', value: stops.length, source: 'saved_trip_snapshot', observedAt: trip.updatedAt || null });
  return {
    answer: selected ? (selected.reason ? 'Lý do được lưu cùng điểm dừng:' : 'Chưa có lý do được lưu cho điểm dừng này.') : `Bản lưu hiện có ${stops.length} điểm dừng${graph.truncated ? ' được hiển thị trong giới hạn truy xuất' : ''}.`,
    evidence, limitations: ['Dữ liệu lấy từ bản lưu, không phải xác minh theo thời gian thực.', ...(trip.needsReplan ? ['Lịch trình cần tính lại; thông tin có thể đã cũ.'] : [])],
    method: 'structured_retrieval',
  };
}

module.exports = { explainTrip };
