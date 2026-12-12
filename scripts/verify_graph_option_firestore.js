// Emulator-only check: never use the developer's configured production project.
process.env.NODE_ENV = 'test';
process.env.FIREBASE_PROJECT_ID = 'demo-navigo-test';
process.env.FIREBASE_AUTH_EMULATOR_HOST = '127.0.0.1:19099';
process.env.FIRESTORE_EMULATOR_HOST = '127.0.0.1:18080';
process.env.URBANAGENT_SAVED_TRIPS_STORE = 'firestore';
delete process.env.FIREBASE_SERVICE_ACCOUNT_JSON;
delete process.env.FIREBASE_SERVICE_ACCOUNT_BASE64;
delete process.env.GOOGLE_APPLICATION_CREDENTIALS;
const { randomUUID } = require('crypto');
const { createSavedTrip, getSavedTrip, deleteSavedTrip } = require('../src/modules/travelerApiV2/savedTrips');
const { saveOption, listOptions } = require('../src/modules/travelerApiV2/tripOptions');
const { buildTripGraph } = require('../src/modules/travelerApiV2/tripGraph');
const { getFirestoreDb } = require('../src/config/firebaseAdmin');

async function main() {
  if (!process.argv.includes('--emulator') || !getFirestoreDb()) throw new Error('Start demo-navigo-test Auth/Firestore emulators and pass --emulator. Cloud writes are disabled.');
  const ownerId = `graph-test-${randomUUID()}`;
  let tripId;
  try {
    const stops = [108, 108.02, 108.01, 108.03].map((lon, index) => ({ stopId: `s${index}`, order: index + 1, dayNumber: 1, poi: { name: `Điểm thử ${index + 1}`, location: { lat: 16, lon } } }));
    const trip = await createSavedTrip({ ownerId, payload: { title: 'Kiểm thử tạm thời', cityId: 'da-nang', preview: { stops, days: [{ dayNumber: 1, stops: stops.map(stop => stop.stopId) }] } } });
    tripId = trip.tripId;
    const option = await saveOption(ownerId, tripId, 'Phương án kiểm thử', { generate: true });
    const options = await listOptions(ownerId, tripId);
    if (!option || options?.length !== 1 || !option.needsReplan || option.preview.optimization.proposedMeters >= option.preview.optimization.originalMeters) throw new Error('Option verification failed');
    if (await listOptions(`${ownerId}-other`, tripId) !== null) throw new Error('Cross-owner access unexpectedly allowed');
    const snapshot = await getSavedTrip({ ownerId, tripId });
    const graph = buildTripGraph({ ...snapshot, preview: options[0].preview });
    if (graph.nodes.filter(node => node.type === 'stop').length !== 4) throw new Error('Graph verification failed');
    console.log('Firestore synthetic trip, optimized option, graph and owner isolation: PASS');
  } finally {
    if (tripId) {
      await deleteSavedTrip({ ownerId, tripId });
      const remaining = await getFirestoreDb().collection('travelerSavedTrips').doc(tripId).get();
      const children = await getFirestoreDb().collection('travelerSavedTrips').doc(tripId).collection('options').limit(1).get();
      if (remaining.exists || !children.empty) throw new Error('Synthetic test cleanup failed');
      console.log('Synthetic Firestore trip and option removed: PASS');
    }
  }
}
main().catch(error => { console.error(`Firebase verification failed: ${error.code || error.message}`); process.exitCode = 1; });
