const crypto = require('crypto');
const { requireFirestoreDb } = require('../../config/firebaseAdmin');
const { getSavedTrip, applyMemoryOption, serializeTrip } = require('./savedTrips');
const { buildDistanceAlternative } = require('./tripAlternative');
const { buildRoadAlternative } = require('./tripRoadAlternative');

const memoryOptions = new Map();
const useMemory = () => process.env.NODE_ENV !== 'production' && process.env.URBANAGENT_SAVED_TRIPS_STORE === 'memory';

async function listOptions(ownerId, tripId) {
  if (!await getSavedTrip({ ownerId, tripId })) return null;
  if (useMemory()) return [...(memoryOptions.get(tripId) || [])];
  const snapshot = await requireFirestoreDb().collection('travelerSavedTrips').doc(tripId).collection('options').orderBy('createdAt', 'desc').limit(20).get();
  return snapshot.docs.map((doc) => ({ ...doc.data(), optionId: doc.id }));
}

async function saveOption(ownerId, tripId, title, { generate = false, road = false } = {}) {
  const trip = await getSavedTrip({ ownerId, tripId });
  if (!trip) return null;
  if (!trip.preview || !Array.isArray(trip.preview.stops)) {
    const error = new Error('NO_PREVIEW'); error.status = 422; throw error;
  }
  const generated = road ? await buildRoadAlternative(trip) : generate ? buildDistanceAlternative(trip) : null;
  if (generated?.error) { const error = new Error(generated.error); error.status = 422; error.details = { skippedDays: generated.skippedDays || [], eligibleDays: generated.eligibleDays || 0 }; throw error; }
  const value = {
    title, createdAt: new Date().toISOString(), sourceTripUpdatedAt: trip.updatedAt,
    preview: generated?.preview || trip.preview, needsReplan: generate || road || trip.needsReplan,
  };
  if (Buffer.byteLength(JSON.stringify(value)) > 500000) {
    const error = new Error('OPTION_TOO_LARGE'); error.status = 413; throw error;
  }
  if (useMemory()) {
    const latest = await getSavedTrip({ ownerId, tripId });
    if (!latest || latest.updatedAt !== trip.updatedAt) { const error = new Error('TRIP_CHANGED'); error.status = 409; throw error; }
    if ((memoryOptions.get(tripId) || []).length >= 20) { const error = new Error('OPTION_LIMIT'); error.status = 409; throw error; }
    const option = { ...value, optionId: crypto.randomUUID() };
    memoryOptions.set(tripId, [option, ...(memoryOptions.get(tripId) || [])]);
    return option;
  }
  const db = requireFirestoreDb();
  const tripRef = db.collection('travelerSavedTrips').doc(tripId);
  const ref = tripRef.collection('options').doc();
  return db.runTransaction(async (transaction) => {
    const parent = await transaction.get(tripRef);
    if (!parent.exists || parent.data().ownerId !== ownerId) return null;
    if (String(parent.data().updatedAt || '') !== String(trip.updatedAt || '')) { const error = new Error('TRIP_CHANGED'); error.status = 409; throw error; }
    const existing = await transaction.get(tripRef.collection('options').limit(20));
    if (existing.size >= 20) { const error = new Error('OPTION_LIMIT'); error.status = 409; throw error; }
    transaction.create(ref, value);
    return { ...value, optionId: ref.id };
  });
}

async function deleteTripWithOptions(ownerId, tripId) {
  if (useMemory()) { memoryOptions.delete(tripId); return; }
  const db = requireFirestoreDb();
  const tripRef = db.collection('travelerSavedTrips').doc(tripId);
  await db.runTransaction(async (transaction) => {
    const parent = await transaction.get(tripRef);
    if (!parent.exists || parent.data().ownerId !== ownerId) return;
    const options = await transaction.get(tripRef.collection('options').limit(20));
    options.docs.forEach(doc => transaction.delete(doc.ref));
    transaction.delete(tripRef);
  });
}

async function applyReviewedOption(ownerId, trip, option, preview) {
  const backup = { title:'Bản trước khi áp dụng phương án', createdAt:new Date().toISOString(), sourceTripUpdatedAt:trip.updatedAt, preview:trip.preview, needsReplan:trip.needsReplan };
  if (useMemory()) {
    const items = memoryOptions.get(trip.tripId) || [];
    if (items.length >= 20) throw Object.assign(new Error('OPTION_LIMIT'), { status:409 });
    const saved = items.find(item => item.optionId === option.optionId);
    if (!saved || JSON.stringify(saved) !== JSON.stringify(option)) throw Object.assign(new Error('TRIP_CHANGED'), { status:409 });
    const result = applyMemoryOption(ownerId, trip.tripId, trip.updatedAt, preview);
    memoryOptions.set(trip.tripId, [{ ...backup, snapshotAt:trip.updatedAt, sourceTripUpdatedAt:result.updatedAt, optionId:crypto.randomUUID() }, ...items]);
    return result;
  }
  const db = requireFirestoreDb(), ref = db.collection('travelerSavedTrips').doc(trip.tripId);
  const optRef = ref.collection('options').doc(option.optionId), backupRef = ref.collection('options').doc();
  return db.runTransaction(async tx => {
    const parent = await tx.get(ref), saved = await tx.get(optRef), options = await tx.get(ref.collection('options').limit(20));
    if (!parent.exists || parent.data().ownerId !== ownerId || String(parent.data().updatedAt || '') !== String(trip.updatedAt || '') || !saved.exists || JSON.stringify({ ...saved.data(), optionId:saved.id }) !== JSON.stringify(option)) throw Object.assign(new Error('TRIP_CHANGED'), { status:409 });
    if (options.size >= 20) throw Object.assign(new Error('OPTION_LIMIT'), { status:409 });
    const updatedAt = new Date(Math.max(Date.now(), (Date.parse(trip.updatedAt) || 0) + 1)).toISOString();
    const updated = { ...parent.data(), preview, itinerary:preview.stops, warnings:preview.warnings || [], needsReplan:false, updatedAt };
    tx.create(backupRef, { ...backup, snapshotAt:trip.updatedAt, sourceTripUpdatedAt:updatedAt });
    tx.set(ref, updated);
    return serializeTrip(trip.tripId, updated);
  });
}

module.exports = { listOptions, saveOption, deleteTripWithOptions, applyReviewedOption };
