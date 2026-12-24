/**
 * Queens Solver — service worker
 *
 * Receives badge update requests from the content script and applies them,
 * since content scripts cannot call chrome.action APIs directly.
 */

const SERVER_URL = "http://localhost:8000";

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message.action === "setBadge") {
    chrome.action.setBadgeText({ text: message.text });
    chrome.action.setBadgeBackgroundColor({ color: message.color });
    return;
  }

  // Requests to the local server are made here rather than in the content
  // script: a fetch from the content script counts as coming from
  // linkedin.com, and Chrome's Local Network Access rules block a public site
  // from reaching localhost. The service worker is exempt via host_permissions.
  if (message.action === "serverFetch") {
    fetch(`${SERVER_URL}${message.path}`, message.init)
      .then(async (r) => sendResponse({ ok: r.ok, status: r.status, body: await r.text() }))
      .catch((err) => sendResponse({ ok: false, status: 0, error: String(err) }));
    return true; // keep the channel open for the async response
  }
});
