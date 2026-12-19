/*
 * Service worker for admin.html (scope: the admin page only, never the public site).
 * Its one job: receive screenshots shared from another app (Android share sheet -> "Events admin"),
 * keep them in the browser's storage, and open the admin page, which shows them ready to upload.
 * Every other request goes to the network as usual.
 */
'use strict';

const DB_NAME = 'events-admin', STORE = 'pending';

function openDB() {
  return new Promise((resolve, reject) => {
    const r = indexedDB.open(DB_NAME, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE, { keyPath: 'key', autoIncrement: true });
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
}

async function savePending(files) {
  const db = await openDB();
  await new Promise((resolve, reject) => {
    const t = db.transaction(STORE, 'readwrite');
    const st = t.objectStore(STORE);
    for (const f of files) {
      st.add({ blob: f, name: f.name || 'shared-image.jpg', type: f.type || '', size: f.size, lastModified: f.lastModified || Date.now() });
    }
    t.oncomplete = resolve;
    t.onerror = () => reject(t.error);
    t.onabort = () => reject(t.error);
  });
  db.close();
}

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));

self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'POST' || !url.searchParams.has('share-target')) return;
  e.respondWith((async () => {
    let n = 0;
    try {
      const form = await e.request.formData();
      const files = form.getAll('images').filter(f => f && typeof f === 'object' && f.size);
      await savePending(files);
      n = files.length;
    } catch (err) {
      return Response.redirect(url.pathname + '?shared=error', 303);
    }
    return Response.redirect(url.pathname + '?shared=' + n, 303);
  })());
});
