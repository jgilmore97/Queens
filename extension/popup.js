const solveBtn = document.getElementById("solve-btn");
const resetBtn = document.getElementById("reset-btn");
const batchToggle = document.getElementById("batch-toggle");
const statusDot = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");
const messageEl = document.getElementById("message");

// Restore persisted batch-placement preference; default to true if unset.
chrome.storage.local.get({ batchPlacement: true }, ({ batchPlacement }) => {
  batchToggle.checked = batchPlacement;
});

batchToggle.addEventListener("change", () => {
  chrome.storage.local.set({ batchPlacement: batchToggle.checked });
});

function setMessage(text, type = "") {
  messageEl.textContent = text;
  messageEl.className = type;
}

function setStatus(connected, modelLoaded) {
  if (!connected) {
    statusDot.className = "err";
    statusText.textContent = "Server not running";
    solveBtn.disabled = true;
    resetBtn.disabled = true;
  } else if (!modelLoaded) {
    statusDot.className = "err";
    statusText.textContent = "Server up — model not loaded";
    solveBtn.disabled = true;
    resetBtn.disabled = true;
  } else {
    statusDot.className = "ok";
    statusText.textContent = "Server ready";
    solveBtn.disabled = false;
    resetBtn.disabled = false;
  }
}

function trySendMessage(tabId, message) {
  return new Promise((resolve) => {
    chrome.tabs.sendMessage(tabId, message, (res) => {
      // Reading lastError marks it handled, so Chrome doesn't log
      // "Receiving end does not exist" when no content script is listening.
      if (chrome.runtime.lastError) {
        resolve({ ok: false });
      } else {
        resolve({ ok: true, res });
      }
    });
  });
}

async function sendToContentScript(action, extra = {}) {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.url || !tab.url.startsWith("https://www.linkedin.com/")) {
    return undefined;
  }

  const message = { action, ...extra };
  let result = await trySendMessage(tab.id, message);

  // Tabs opened before the extension was (re)loaded have no live content
  // script. Inject it on demand and retry once.
  if (!result.ok) {
    try {
      await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        files: ["content.js"],
      });
      result = await trySendMessage(tab.id, message);
    } catch (_) {
      return undefined;
    }
  }

  return result.ok ? result.res : undefined;
}

// Check server status on open
sendToContentScript("check").then((res) => {
  if (!res) {
    setStatus(false, false);
    setMessage("Could not reach the content script.\nMake sure you're on linkedin.com.");
    return;
  }
  setStatus(res.connected, res.model_loaded);
  if (!res.connected) {
    setMessage(
      "Start the server from the repo root:\nmake server"
    );
  }
});

solveBtn.addEventListener("click", async () => {
  solveBtn.disabled = true;
  resetBtn.disabled = true;
  setMessage("Extracting puzzle…");

  const batchPlacement = document.getElementById("batch-toggle").checked;
  const res = await sendToContentScript("solve", { batchPlacement });

  solveBtn.disabled = false;
  resetBtn.disabled = false;

  if (!res) {
    setMessage("No response from page. Reload and try again.", "error");
  } else if (res.success) {
    setMessage(`Placed ${res.count} queens.`, "success");
  } else {
    setMessage(res.error, "error");
  }
});

resetBtn.addEventListener("click", async () => {
  solveBtn.disabled = true;
  resetBtn.disabled = true;
  setMessage("Resetting board…");

  const res = await sendToContentScript("reset");

  solveBtn.disabled = false;
  resetBtn.disabled = false;

  if (res && res.success) {
    const noun = res.count === 1 ? "queen" : "queens";
    setMessage(`Removed ${res.count} ${noun}.`, "success");
  } else {
    setMessage("Could not reset board.", "error");
  }
});
