const express = require('express');
const { getPoiDataQualityReport, loadPOIsForEdaSource } = require('../../services/poiDataService');
const { getCityConfig, listCityConfigs } = require('../cities/cityConfig');
const { sendError, sendSuccess, travelerApiV2Context } = require('./requestContext');
const { searchTravelerPois } = require('./poiSearch');
const { getTravelerRecommendations, validateRecommendationRequest } = require('./recommendations');
const { requireFirebaseAuth } = require('../../middleware/firebaseAuth');
const { serializeCity, serializeCityStatus, serializePoi } = require('./serializers');
const { buildTripPreview } = require('./tripPreview');
const { buildTripGraph } = require('./tripGraph');
const { explainTrip } = require('./tripExplain');
const { listOptions, saveOption, applyReviewedOption } = require('./tripOptions');
const { candidateForTrip, assessmentToken, makeAppliedPreview } = require('./tripOptionApply');
const { getApprovedPoiMedia, getMediaForSavedStop } = require('./mediaRegistry');
const { answerGraphQuestion } = require('./tripGraphRag');
const { assessOption } = require('./tripOptionAssessment');
const { fetchOSRMRoute } = require('../../expert_system/expert_system');
const { createEndpointRateLimit } = require('../../middleware/endpointRateLimit');
const { createEndpointConcurrencyLimit } = require('../../middleware/endpointConcurrencyLimit');
const graphAiRateLimit = createEndpointRateLimit({ name: 'trip_graph_ai', maxRequests: 10, windowMs: 60000 });
const graphAiAdmission = createEndpointConcurrencyLimit({ name: 'trip_graph_ai', maxActive: 4 });
const { validateTripPreviewRequest } = require('./tripPreviewValidation');
const { partnerService } = require('../partners/partnerService');
const {
  addStopToSavedTrip,
  createSavedTrip,
  deleteSavedTrip,
  getSavedTrip,
  listSavedTrips,
  removeStopFromSavedTrip,
  reorderSavedTripStops,
  replanSavedTrip,
  updateSavedTrip,
} = require('./savedTrips');

const router = express.Router();

function requireSupportedCity(req, res) {
  const cityId = req.params.cityId || req.query.cityId || req.body?.cityId;
  if (!cityId) {
    sendError(req, res, 400, 'VALIDATION_ERROR', 'cityId is required', {
      details: [{ field: 'cityId', rule: 'required' }],
    });
    return null;
  }
  const city = getCityConfig(cityId);
  if (!city) {
    sendError(req, res, 422, 'CITY_NOT_SUPPORTED', 'City is not supported in Phase 2.', {
      details: [{ field: 'cityId', value: cityId }],
    });
    return null;
  }
  return city;
}

router.use(travelerApiV2Context);

router.get('/cities', (req, res) => {
  sendSuccess(req, res, {
    cities: listCityConfigs().map(serializeCity),
  });
});

router.get('/cities/:cityId/status', async (req, res) => {
  try {
    const city = requireSupportedCity(req, res);
    if (!city) return;
    const quality = await getPoiDataQualityReport();
    sendSuccess(req, res, serializeCityStatus(city, quality), { cityId: city.cityId });
  } catch (error) {
    sendError(req, res, 500, 'INTERNAL_ERROR', 'Failed to read city status');
  }
});

router.get('/pois/search', async (req, res) => {
  try {
    const city = requireSupportedCity(req, res);
    if (!city) return;
    const { pois } = await loadPOIsForEdaSource({
      cityId: city.cityId,
      source: req.query.source,
    });
    const result = searchTravelerPois(pois, req.query);
    if (result.error) {
      sendError(req, res, 400, 'VALIDATION_ERROR', 'Invalid pagination parameter', {
        cityId: city.cityId,
        details: [result.error],
      });
      return;
    }
    sendSuccess(req, res, result, { cityId: city.cityId });
  } catch (error) {
    sendError(req, res, 500, 'INTERNAL_ERROR', 'Failed to search POIs');
  }
});

router.get('/pois/:poiId/media', async (req, res) => {
  if (process.env.URBANAGENT_TRIP_GRAPH_ENABLED === 'false') return sendError(req, res, 404, 'NOT_FOUND', 'Tính năng chưa được bật.');
  try {
    const city = requireSupportedCity(req, res);
    if (!city) return;
    const { pois } = await loadPOIsForEdaSource({ cityId: city.cityId, source: 'all' });
    const poi = pois.find(item => item.globalId === req.params.poiId || item.id === req.params.poiId);
    if (!poi) return sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy địa điểm.');
    return sendSuccess(req, res, { media: getApprovedPoiMedia(poi.globalId || poi.id) }, { cityId: city.cityId });
  } catch { return sendError(req, res, 500, 'INTERNAL_ERROR', 'Không thể tải ảnh địa điểm.'); }
});

router.get('/pois/:poiId', async (req, res) => {
  try {
    const city = requireSupportedCity(req, res);
    if (!city) return;
    const { pois } = await loadPOIsForEdaSource({
      cityId: city.cityId,
      source: 'all',
    });
    const poi = pois.find((item) => item.globalId === req.params.poiId || item.id === req.params.poiId);
    if (!poi) {
      sendError(req, res, 404, 'NOT_FOUND', 'POI not found.', { cityId: city.cityId });
      return;
    }
    sendSuccess(req, res, { poi: serializePoi(poi) }, { cityId: city.cityId });
  } catch (error) {
    sendError(req, res, 500, 'INTERNAL_ERROR', 'Failed to read POI detail');
  }
});

router.get('/pois/:poiId/partner-state', async (req, res) => {
  try {
    const city = requireSupportedCity(req, res);
    if (!city) return;
    const { pois } = await loadPOIsForEdaSource({ cityId: city.cityId, source: 'all' });
    const poi = pois.find((item) => item.globalId === req.params.poiId || item.id === req.params.poiId);
    if (!poi) return sendError(req, res, 404, 'NOT_FOUND', 'POI not found.', { cityId: city.cityId });
    const guestCount = req.query.guestCount ? Number(req.query.guestCount) : null;
    if (guestCount !== null && (!Number.isInteger(guestCount) || guestCount < 1 || guestCount > 20)) {
      return sendError(req, res, 400, 'VALIDATION_ERROR', 'guestCount must be an integer between 1 and 20');
    }
    const partnerState = await partnerService.resolve(poi, {
      requestedDates: req.query.checkIn || req.query.checkOut
        ? { checkIn: req.query.checkIn || null, checkOut: req.query.checkOut || null }
        : null,
      guestCount,
    });
    return sendSuccess(req, res, { partnerState }, { cityId: city.cityId });
  } catch {
    return sendError(req, res, 503, 'PROVIDER_UNAVAILABLE', 'Partner status is temporarily unavailable');
  }
});

router.post('/recommendations', async (req, res) => {
  try {
    const validation = validateRecommendationRequest(req.body);
    if (validation.error) {
      sendError(req, res, 400, 'VALIDATION_ERROR', 'Invalid recommendation request', {
        details: [validation.error],
      });
      return;
    }

    const city = requireSupportedCity(req, res);
    if (!city) return;

    const result = await getTravelerRecommendations({
      query: validation.query,
      context: validation.context,
      limit: validation.limit,
      cityId: city.cityId,
    });
    sendSuccess(req, res, result, { cityId: city.cityId });
  } catch (error) {
    sendError(req, res, 500, 'INTERNAL_ERROR', 'Failed to recommend POIs');
  }
});

router.post('/trips/preview', async (req, res) => {
  try {
    const validation = validateTripPreviewRequest(req.body);
    if (validation.errors) {
      sendError(req, res, 400, 'VALIDATION_ERROR', 'Invalid trip preview request', {
        details: validation.errors,
      });
      return;
    }

    const city = getCityConfig(validation.value.cityId);
    if (!city) {
      sendError(req, res, 422, 'CITY_NOT_SUPPORTED', 'Only da-nang is supported in this release.', {
        details: { cityId: validation.value.cityId },
      });
      return;
    }

    const result = await buildTripPreview(validation.value);
    if (result.error) {
      sendError(req, res, result.error.status, result.error.code, result.error.message, {
        cityId: validation.value.cityId,
        details: result.error.details,
      });
      return;
    }

    sendSuccess(req, res, { trip: result.trip }, { cityId: city.cityId });
  } catch (error) {
    sendError(req, res, 500, 'INTERNAL_ERROR', 'Failed to create trip preview');
  }
});

router.post('/trips', requireFirebaseAuth, async (req, res) => {
  try {
    const trip = await createSavedTrip({
      ownerId: req.user.uid,
      payload: req.body || {},
    });
    sendSuccess(req, res, { trip }, { status: 201, cityId: trip.cityId });
  } catch (error) {
    sendError(req, res, error.status || 500, 'PERSISTENCE_ERROR', 'Không thể lưu lịch trình.');
  }
});

router.get('/trips', requireFirebaseAuth, async (req, res) => {
  try {
    const trips = await listSavedTrips(req.user.uid);
    sendSuccess(req, res, { trips, total: trips.length });
  } catch (error) {
    sendError(req, res, error.status || 500, 'PERSISTENCE_ERROR', 'Không thể tải danh sách lịch trình.');
  }
});

router.get('/trips/:tripId/options', requireFirebaseAuth, async (req, res) => {
  if (process.env.URBANAGENT_TRIP_GRAPH_ENABLED === 'false') return sendError(req, res, 404, 'NOT_FOUND', 'Tính năng chưa được bật.');
  try {
    const options = await listOptions(req.user.uid, req.params.tripId);
    if (!options) return sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy lịch trình đã lưu.');
    res.set('Cache-Control', 'private, no-store');
    return sendSuccess(req, res, { options });
  } catch { return sendError(req, res, 500, 'PERSISTENCE_ERROR', 'Không thể tải các phương án.'); }
});

router.post('/trips/:tripId/options', requireFirebaseAuth, async (req, res) => {
  if (process.env.URBANAGENT_TRIP_GRAPH_ENABLED === 'false') return sendError(req, res, 404, 'NOT_FOUND', 'Tính năng chưa được bật.');
  const title = typeof req.body?.title === 'string' ? req.body.title.trim() : '';
  if (!title || title.length > 120) return sendError(req, res, 400, 'VALIDATION_ERROR', 'Tên phương án phải có từ 1 đến 120 ký tự.');
  try {
    const option = await saveOption(req.user.uid, req.params.tripId, title);
    if (!option) return sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy lịch trình đã lưu.');
    return sendSuccess(req, res, { option }, { status: 201 });
  } catch (error) { return sendError(req, res, error.status || 500, error.message === 'NO_PREVIEW' ? 'NO_PREVIEW' : 'PERSISTENCE_ERROR', 'Không thể lưu phương án.'); }
});

router.post('/trips/:tripId/options/optimize', requireFirebaseAuth, graphAiRateLimit, graphAiAdmission, async (req, res) => {
  if (process.env.URBANAGENT_TRIP_GRAPH_ENABLED === 'false') return sendError(req, res, 404, 'NOT_FOUND', 'Tính năng chưa được bật.');
  try {
    const option = await saveOption(req.user.uid, req.params.tripId, 'Phương án giảm khoảng cách ước tính', { generate: true });
    if (!option) return sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy lịch trình đã lưu.');
    return sendSuccess(req, res, { option }, { status: 201 });
  } catch (error) {
    if (error.message === 'NO_IMPROVEMENT') return sendSuccess(req, res, { option: null, outcome: error.details?.eligibleDays ? 'unchanged' : 'insufficient_data', message: error.details?.eligibleDays ? 'Chưa tìm được thứ tự tốt hơn trong các ngày đủ dữ liệu. Giữ nguyên lịch trình.' : 'Chưa đủ dữ liệu để tối ưu: cần 3–8 điểm có tọa độ trong một ngày (hoặc từ 2 điểm khi có vị trí xuất phát). Với đường bộ, mỗi điểm cần thời lượng 15–480 phút.', skippedDays: error.details?.skippedDays || [] });
    const message = error.message === 'NO_IMPROVEMENT' ? 'Không tìm được thứ tự ngắn hơn với dữ liệu hiện có.' : error.message === 'TRIP_NOT_READY' ? 'Hãy lưu và tính lại lịch trình trước khi tạo phương án.' : 'Không thể tạo phương án. Hãy thử lại.';
    return sendError(req, res, error.status || 500, error.message === 'NO_IMPROVEMENT' ? 'NO_IMPROVEMENT' : error.message === 'TRIP_NOT_READY' ? 'TRIP_NOT_READY' : 'OPTION_ERROR', message);
  }
});

router.post('/trips/:tripId/options/optimize-road', requireFirebaseAuth, graphAiRateLimit, graphAiAdmission, async (req, res) => {
  if (process.env.URBANAGENT_TRIP_GRAPH_ENABLED === 'false') return sendError(req, res, 404, 'NOT_FOUND', 'Tính năng chưa được bật.');
  try {
    const option = await saveOption(req.user.uid, req.params.tripId, 'Phương án giảm thời gian đường bộ', { road: true });
    if (!option) return sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy lịch trình.');
    return sendSuccess(req, res, { option }, { status: 201 });
  } catch (error) {
    if (error.message === 'NO_IMPROVEMENT') return sendSuccess(req, res, { option: null, outcome: error.details?.eligibleDays ? 'unchanged' : 'insufficient_data', message: error.details?.eligibleDays ? 'Chưa tìm được thứ tự tốt hơn trong các ngày đủ dữ liệu. Giữ nguyên lịch trình.' : 'Chưa đủ dữ liệu để tối ưu: cần 3–8 điểm có tọa độ trong một ngày (hoặc từ 2 điểm khi có vị trí xuất phát). Với đường bộ, mỗi điểm cần thời lượng 15–480 phút.', skippedDays: error.details?.skippedDays || [] });
    const codes = ['ROUTE_UNAVAILABLE', 'WINDOW_CONFLICT', 'UNSUPPORTED_TRANSPORT', 'NO_IMPROVEMENT', 'TRIP_NOT_READY'];
    const code = codes.includes(error.message) ? error.message : 'OPTION_ERROR';
    return sendError(req, res, code === 'ROUTE_UNAVAILABLE' ? 503 : error.status || 500, code, 'Không thể tạo phương án đường bộ với dữ liệu hiện có.');
  }
});

router.post('/trips/:tripId/options/:optionId/assess', requireFirebaseAuth, graphAiRateLimit, graphAiAdmission, async (req, res) => {
  if (process.env.URBANAGENT_TRIP_GRAPH_ENABLED === 'false') return sendError(req, res, 404, 'NOT_FOUND', 'Tính năng chưa được bật.');
  if (!/^[A-Za-z0-9_-]{1,128}$/.test(req.params.optionId)) return sendError(req, res, 400, 'VALIDATION_ERROR', 'Mã phương án không hợp lệ.');
  if (req.body?.startAtFirstStop !== undefined && typeof req.body.startAtFirstStop !== 'boolean') return sendError(req, res, 400, 'VALIDATION_ERROR', 'Lựa chọn điểm bắt đầu không hợp lệ.');
  try {
    const trip = await getSavedTrip({ ownerId: req.user.uid, tripId: req.params.tripId });
    if (!trip) return sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy lịch trình.');
    const options = await listOptions(req.user.uid, req.params.tripId);
    const option = options?.find(item => item.optionId === req.params.optionId);
    if (!option) return sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy phương án.');
    if (option.sourceTripUpdatedAt !== trip.updatedAt) return sendError(req, res, 409, 'TRIP_CHANGED', 'Lịch trình đã thay đổi sau khi lưu phương án.');
    const candidate = candidateForTrip(trip, option);
    const assessment = await assessOption(trip, candidate, fetchOSRMRoute, { startAtFirstStop: req.body?.startAtFirstStop === true });
    if (assessment.error === 'ROUTE_UNAVAILABLE') return sendError(req, res, 503, 'ROUTE_UNAVAILABLE', 'Không lấy được tuyến đường bộ để kiểm tra.');
    if (assessment.error) return sendError(req, res, 422, assessment.error, 'Không đủ dữ liệu hoặc chưa hỗ trợ phương tiện để kiểm tra phương án.');
    assessment.reviewToken = assessmentToken(trip, option, assessment);
    res.set('Cache-Control', 'private, no-store');
    return sendSuccess(req, res, { assessment });
  } catch (error) { return sendError(req, res, error.status || 503, error.status ? 'INVALID_OPTION' : 'ROUTE_UNAVAILABLE', 'Không thể kiểm tra phương án.'); }
});

router.post('/trips/:tripId/options/:optionId/apply', requireFirebaseAuth, graphAiRateLimit, graphAiAdmission, async (req,res) => {
  if (process.env.URBANAGENT_TRIP_GRAPH_ENABLED === 'false') return sendError(req,res,404,'NOT_FOUND','Tính năng chưa được bật.');
  if (!/^[A-Za-z0-9_-]{1,128}$/.test(req.params.optionId) || !/^[a-f0-9]{64}$/.test(req.body?.reviewToken || '') || req.body?.acknowledgeUnknownHours !== true || (req.body?.startAtFirstStop !== undefined && typeof req.body.startAtFirstStop !== 'boolean')) return sendError(req,res,400,'VALIDATION_ERROR','Cần kiểm tra phương án và xác nhận giờ mở cửa chưa được xác minh.');
  try {
    const trip = await getSavedTrip({ ownerId:req.user.uid, tripId:req.params.tripId });
    if (!trip) return sendError(req,res,404,'NOT_FOUND','Không tìm thấy lịch trình.');
    const option = (await listOptions(req.user.uid, trip.tripId))?.find(item => item.optionId === req.params.optionId);
    if (!option) return sendError(req,res,404,'NOT_FOUND','Không tìm thấy phương án.');
    if (option.sourceTripUpdatedAt !== trip.updatedAt) return sendError(req,res,409,'TRIP_CHANGED','Lịch trình đã thay đổi.');
    const candidate = candidateForTrip(trip, option);
    const assessment = await assessOption(trip, candidate, fetchOSRMRoute, { startAtFirstStop: req.body?.startAtFirstStop === true });
    if (assessment.error === 'ROUTE_UNAVAILABLE') return sendError(req,res,503,'ROUTE_UNAVAILABLE','Không lấy được tuyến đường bộ.');
    if (assessment.error || !assessment.canApply) return sendError(req,res,422,'ASSESSMENT_INCOMPLETE','Phương án chưa đủ dữ liệu hoặc vượt khung giờ.');
    if (assessmentToken(trip, option, assessment) !== req.body.reviewToken) return sendError(req,res,409,'ASSESSMENT_CHANGED','Tuyến hoặc lịch trình đã thay đổi; hãy kiểm tra lại.');
    const preview = makeAppliedPreview(trip, candidate, assessment);
    const updated = await applyReviewedOption(req.user.uid, trip, option, preview);
    return sendSuccess(req,res,{ trip:updated });
  } catch (error) { return sendError(req,res,error.status || 503,error.status ? error.message : 'ROUTE_UNAVAILABLE','Không thể áp dụng phương án.'); }
});

router.post('/trips/:tripId/explain', requireFirebaseAuth, graphAiRateLimit, graphAiAdmission, async (req, res) => {
  if (process.env.URBANAGENT_TRIP_GRAPH_ENABLED === 'false') return sendError(req, res, 404, 'NOT_FOUND', 'Tính năng chưa được bật.');
  if (req.body?.stopId !== undefined && (typeof req.body.stopId !== 'string' || !req.body.stopId || req.body.stopId.length > 240)) return sendError(req, res, 400, 'VALIDATION_ERROR', 'stopId không hợp lệ.');
  if (req.body?.question !== undefined && (typeof req.body.question !== 'string' || !req.body.question.trim() || req.body.question.length > 500)) return sendError(req, res, 400, 'VALIDATION_ERROR', 'Câu hỏi không hợp lệ.');
  if (req.body?.optionId !== undefined && (typeof req.body.optionId !== 'string' || !/^[A-Za-z0-9_-]{1,128}$/.test(req.body.optionId))) return sendError(req, res, 400, 'VALIDATION_ERROR', 'Mã phương án không hợp lệ.');
  if (req.body?.useAI !== undefined && typeof req.body.useAI !== 'boolean') return sendError(req, res, 400, 'VALIDATION_ERROR', 'useAI không hợp lệ.');
  if (req.body?.useAI && (!req.body.question || process.env.URBANAGENT_GRAPH_RAG_ENABLED !== 'true')) return sendError(req, res, 503, 'AI_NOT_CONFIGURED', 'Giải thích AI chưa được cấu hình.');
  try {
    const trip = await getSavedTrip({ ownerId: req.user.uid, tripId: req.params.tripId });
    if (!trip) return sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy lịch trình đã lưu.');
    let snapshot = trip;
    if (req.body?.optionId) {
      const options = await listOptions(req.user.uid, req.params.tripId);
      const option = options?.find(item => item.optionId === req.body.optionId);
      if (!option) return sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy phương án.');
      snapshot = { ...trip, preview: option.preview, itinerary: option.preview?.stops || [], needsReplan: option.needsReplan, updatedAt: option.sourceTripUpdatedAt, graphOption: { title: option.title, sourceTripUpdatedAt: option.sourceTripUpdatedAt, currentTripUpdatedAt: trip.updatedAt } };
    }
    const explanation = req.body?.useAI ? await answerGraphQuestion(snapshot, req.body.question.trim()) : explainTrip(snapshot, { stopId: req.body?.stopId, question: req.body?.question });
    if (!explanation) return sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy điểm dừng.');
    res.set('Cache-Control', 'private, no-store');
    return sendSuccess(req, res, { explanation }, { cityId: trip.cityId });
  } catch (error) {
    const code = ['MODEL_TIMEOUT', 'MODEL_RATE_LIMIT', 'MODEL_UNAVAILABLE', 'MODEL_NOT_CONFIGURED', 'MODEL_ACCESS_DENIED', 'MODEL_NOT_FOUND', 'MODEL_REQUEST_REJECTED', 'MODEL_INCOMPLETE'].includes(error.code) ? error.code : 'EXPLANATION_UNAVAILABLE';
    return sendError(req, res, error.status || 503, code, 'Không thể giải thích chuyến đi lúc này.');
  }
});

router.get('/trips/:tripId/stops/:stopId/media', requireFirebaseAuth, async (req, res) => {
  if (process.env.URBANAGENT_TRIP_GRAPH_ENABLED === 'false') return sendError(req,res,404,'NOT_FOUND','Tính năng chưa được bật.');
  try {
    const trip = await getSavedTrip({ ownerId: req.user.uid, tripId: req.params.tripId });
    if (!trip) return sendError(req,res,404,'NOT_FOUND','Không tìm thấy chuyến đi.');
    let preview = trip.preview;
    if (req.query.optionId) {
      const option = (await listOptions(req.user.uid, req.params.tripId))?.find(o => o.optionId === req.query.optionId);
      if (!option) return sendError(req,res,404,'NOT_FOUND','Không tìm thấy phương án.');
      preview = option.preview;
    }
    const stop = preview?.stops?.find(s => s.stopId === req.params.stopId);
    if (!stop) return sendError(req,res,404,'NOT_FOUND','Không tìm thấy điểm dừng.');
    res.set('Cache-Control','private, no-store');
    return sendSuccess(req,res,{media:getMediaForSavedStop(stop)});
  } catch { return sendError(req,res,500,'PERSISTENCE_ERROR','Không thể tải ảnh.'); }
});

router.get('/trips/:tripId/graph', requireFirebaseAuth, async (req, res) => {
  if (process.env.URBANAGENT_TRIP_GRAPH_ENABLED === 'false') return sendError(req, res, 404, 'NOT_FOUND', 'Tính năng chưa được bật.');
  try {
    const trip = await getSavedTrip({ ownerId: req.user.uid, tripId: req.params.tripId });
    if (!trip) return sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy lịch trình đã lưu.');
    const optionId = req.query.optionId;
    if (optionId !== undefined && (typeof optionId !== 'string' || !/^[A-Za-z0-9_-]{1,128}$/.test(optionId))) return sendError(req, res, 400, 'VALIDATION_ERROR', 'Mã phương án không hợp lệ.');
    let snapshot = trip;
    let option = null;
    if (optionId) {
      const options = await listOptions(req.user.uid, req.params.tripId);
      option = options?.find(item => item.optionId === optionId);
      if (!option) return sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy phương án.');
      snapshot = { ...trip, preview: option.preview, itinerary: option.preview?.stops || [], needsReplan: option.needsReplan, updatedAt: option.sourceTripUpdatedAt };
    }
    res.set('Cache-Control', 'private, no-store');
    return sendSuccess(req, res, { graph: { ...buildTripGraph(snapshot), options: (await listOptions(req.user.uid, req.params.tripId) || []).map(item => ({ optionId: item.optionId, title: item.title })), transport: trip.transport, option: option ? { optionId: option.optionId, title: option.title, createdAt: option.createdAt } : null, aiProvider: process.env.URBANAGENT_AI_PROVIDER === 'gemini' ? 'gemini' : 'openai' } }, { cityId: trip.cityId });
  } catch {
    return sendError(req, res, 500, 'PERSISTENCE_ERROR', 'Không thể tải quan hệ chuyến đi.');
  }
});

router.get('/trips/:tripId', requireFirebaseAuth, async (req, res) => {
  try {
    const trip = await getSavedTrip({
      ownerId: req.user.uid,
      tripId: req.params.tripId,
    });
    if (!trip) {
      sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy lịch trình đã lưu.');
      return;
    }
    sendSuccess(req, res, { trip }, { cityId: trip.cityId });
  } catch (error) {
    sendError(req, res, error.status || 500, 'PERSISTENCE_ERROR', 'Không thể mở lịch trình đã lưu.');
  }
});

router.patch('/trips/:tripId', requireFirebaseAuth, async (req, res) => {
  try {
    const trip = await updateSavedTrip({
      ownerId: req.user.uid,
      tripId: req.params.tripId,
      payload: req.body || {},
    });
    if (!trip) {
      sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy lịch trình đã lưu.');
      return;
    }
    sendSuccess(req, res, { trip }, { cityId: trip.cityId });
  } catch (error) {
    sendError(req, res, error.status || 500, 'PERSISTENCE_ERROR', 'Không thể cập nhật lịch trình.');
  }
});

router.post('/trips/:tripId/replan', requireFirebaseAuth, async (req, res) => {
  try {
    const trip = await replanSavedTrip({
      ownerId: req.user.uid,
      tripId: req.params.tripId,
    });
    if (!trip) {
      sendError(req, res, 404, 'NOT_FOUND', 'KhÃ´ng tÃ¬m tháº¥y lá»‹ch trÃ¬nh Ä‘Ã£ lÆ°u.');
      return;
    }
    sendSuccess(req, res, { trip }, { cityId: trip.cityId });
  } catch (error) {
    sendError(req, res, error.status || 500, error.code || 'LIFECYCLE_ERROR', 'KhÃ´ng thá»ƒ táº¡o láº¡i lá»‹ch trÃ¬nh.', {
      details: error.details || [],
    });
  }
});

router.post('/trips/:tripId/stops', requireFirebaseAuth, async (req, res) => {
  try {
    const trip = await addStopToSavedTrip({
      ownerId: req.user.uid,
      tripId: req.params.tripId,
      payload: req.body || {},
    });
    if (!trip) {
      sendError(req, res, 404, 'NOT_FOUND', 'KhÃ´ng tÃ¬m tháº¥y lá»‹ch trÃ¬nh Ä‘Ã£ lÆ°u.');
      return;
    }
    sendSuccess(req, res, { trip }, { cityId: trip.cityId });
  } catch (error) {
    sendError(req, res, error.status || 500, error.code || 'LIFECYCLE_ERROR', 'KhÃ´ng thá»ƒ thÃªm Ä‘iá»ƒm dá»«ng.', {
      details: error.details || [],
    });
  }
});

router.patch('/trips/:tripId/stops/reorder', requireFirebaseAuth, async (req, res) => {
  try {
    const trip = await reorderSavedTripStops({
      ownerId: req.user.uid,
      tripId: req.params.tripId,
      payload: req.body || {},
    });
    if (!trip) {
      sendError(req, res, 404, 'NOT_FOUND', 'KhÃ´ng tÃ¬m tháº¥y lá»‹ch trÃ¬nh Ä‘Ã£ lÆ°u.');
      return;
    }
    sendSuccess(req, res, { trip }, { cityId: trip.cityId });
  } catch (error) {
    sendError(req, res, error.status || 500, error.code || 'LIFECYCLE_ERROR', 'KhÃ´ng thá»ƒ sáº¯p xáº¿p láº¡i Ä‘iá»ƒm dá»«ng.', {
      details: error.details || [],
    });
  }
});

router.delete('/trips/:tripId/stops/:stopId', requireFirebaseAuth, async (req, res) => {
  try {
    const trip = await removeStopFromSavedTrip({
      ownerId: req.user.uid,
      tripId: req.params.tripId,
      stopId: req.params.stopId,
    });
    if (!trip) {
      sendError(req, res, 404, 'NOT_FOUND', 'KhÃ´ng tÃ¬m tháº¥y lá»‹ch trÃ¬nh Ä‘Ã£ lÆ°u.');
      return;
    }
    sendSuccess(req, res, { trip }, { cityId: trip.cityId });
  } catch (error) {
    sendError(req, res, error.status || 500, error.code || 'LIFECYCLE_ERROR', 'KhÃ´ng thá»ƒ xÃ³a Ä‘iá»ƒm dá»«ng.', {
      details: error.details || [],
    });
  }
});

router.delete('/trips/:tripId', requireFirebaseAuth, async (req, res) => {
  try {
    const deleted = await deleteSavedTrip({
      ownerId: req.user.uid,
      tripId: req.params.tripId,
    });
    if (!deleted) {
      sendError(req, res, 404, 'NOT_FOUND', 'Không tìm thấy lịch trình đã lưu.');
      return;
    }
    sendSuccess(req, res, { deleted: true, tripId: req.params.tripId });
  } catch (error) {
    sendError(req, res, error.status || 500, 'PERSISTENCE_ERROR', 'Không thể xóa lịch trình.');
  }
});

module.exports = {
  travelerApiV2Router: router,
  requireSupportedCity,
};
