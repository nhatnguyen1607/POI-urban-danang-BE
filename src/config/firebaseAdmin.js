const admin = require('firebase-admin');
const { getAuth } = require('firebase-admin/auth');
const { getFirestore } = require('firebase-admin/firestore');
const fs = require('fs');
const path = require('path');
const { loadLocalEnv } = require('./loadLocalEnv');

loadLocalEnv();

function parseServiceAccount() {
  if (process.env.FIREBASE_SERVICE_ACCOUNT_JSON) {
    return JSON.parse(process.env.FIREBASE_SERVICE_ACCOUNT_JSON);
  }

  if (process.env.FIREBASE_SERVICE_ACCOUNT_BASE64) {
    return JSON.parse(Buffer.from(process.env.FIREBASE_SERVICE_ACCOUNT_BASE64, 'base64').toString('utf8'));
  }

  const localServiceAccountPath = path.resolve(
    __dirname,
    '..',
    '..',
    'poi-urban-firebase-adminsdk-fbsvc-3613b15e7b.json',
  );
  if (process.env.NODE_ENV !== 'test' && fs.existsSync(localServiceAccountPath)) {
    return JSON.parse(fs.readFileSync(localServiceAccountPath, 'utf8'));
  }

  return null;
}

function initializeFirebaseAdmin() {
  if (process.env.NODE_ENV === 'test' && process.env.URBANAGENT_SAVED_TRIPS_STORE === 'memory') return null;
  if (admin.getApps().length) return admin.getApp();

  // Explicitly isolated emulator setup; never select real credentials here.
  if (process.env.NODE_ENV === 'test' && /^demo-[a-z0-9-]+$/.test(process.env.FIREBASE_PROJECT_ID || '') && /^(localhost|127\.0\.0\.1):\d+$/.test(process.env.FIREBASE_AUTH_EMULATOR_HOST || '') && /^(localhost|127\.0\.0\.1):\d+$/.test(process.env.FIRESTORE_EMULATOR_HOST || '')) {
    return admin.initializeApp({ projectId: process.env.FIREBASE_PROJECT_ID });
  }

  const serviceAccount = parseServiceAccount();
  if (serviceAccount) {
    return admin.initializeApp({
      credential: admin.cert(serviceAccount),
      projectId: serviceAccount.project_id || process.env.FIREBASE_PROJECT_ID,
    });
  }

  if (process.env.GOOGLE_APPLICATION_CREDENTIALS) {
    return admin.initializeApp({
      credential: admin.applicationDefault(),
      projectId: process.env.FIREBASE_PROJECT_ID,
    });
  }

  return null;
}

const firebaseAdminApp = initializeFirebaseAdmin();

function getFirebaseAdminDiagnostics() {
  return {
    hasServiceAccountJson: Boolean(process.env.FIREBASE_SERVICE_ACCOUNT_JSON),
    serviceAccountJsonLength: process.env.FIREBASE_SERVICE_ACCOUNT_JSON?.length || 0,
    hasServiceAccountBase64: Boolean(process.env.FIREBASE_SERVICE_ACCOUNT_BASE64),
    serviceAccountBase64Length: process.env.FIREBASE_SERVICE_ACCOUNT_BASE64?.length || 0,
    hasGoogleApplicationCredentials: Boolean(process.env.GOOGLE_APPLICATION_CREDENTIALS),
    firebaseProjectId: process.env.FIREBASE_PROJECT_ID || null,
    hasLocalServiceAccountFile: fs.existsSync(
      path.resolve(__dirname, '..', '..', 'poi-urban-firebase-adminsdk-fbsvc-3613b15e7b.json'),
    ),
  };
}

function isFirebaseAdminReady() {
  return Boolean(firebaseAdminApp);
}

function getFirebaseAuth() {
  if (!firebaseAdminApp) return null;
  return getAuth(firebaseAdminApp);
}

function getFirestoreDb() {
  if (!firebaseAdminApp) return null;
  return getFirestore(firebaseAdminApp);
}

function requireFirestoreDb() {
  const db = getFirestoreDb();
  if (!db) {
    const error = new Error(
      'Firestore is not configured. Set FIREBASE_SERVICE_ACCOUNT_JSON, FIREBASE_SERVICE_ACCOUNT_BASE64, or GOOGLE_APPLICATION_CREDENTIALS.',
    );
    error.code = 'FIRESTORE_NOT_CONFIGURED';
    error.status = 503;
    throw error;
  }
  return db;
}

module.exports = {
  admin,
  getFirebaseAuth,
  getFirestoreDb,
  requireFirestoreDb,
  getFirebaseAdminDiagnostics,
  isFirebaseAdminReady,
};
