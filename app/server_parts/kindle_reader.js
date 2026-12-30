#!/usr/bin/env node
/*
 * Drive the Kindle Cloud Reader in a real (headful) Chrome window.
 *
 * Usage:
 *   node kindle_reader.js open    <asin> current <screenshot-path>
 *   node kindle_reader.js capture <asin> current|next|previous <screenshot-path>
 *   node kindle_reader.js close   <asin> current <screenshot-path>
 *
 * The browser keeps a dedicated persistent profile under the screenshot
 * directory, so an Amazon sign-in survives between commands. Login is done by
 * the user in the visible Chrome window; this script only reports whether the
 * reader is ready, captures the visible page as a PNG for OCR, and sends
 * trusted ArrowRight / ArrowLeft key events for page turns.
 */
"use strict";

const { spawn, execFileSync } = require("child_process");
const fs = require("fs");
const net = require("net");
const path = require("path");

const action = String(process.argv[2] || "capture").trim();
const asin = String(process.argv[3] || "").trim();
const direction = String(process.argv[4] || "current").trim();
const screenshotPath = String(process.argv[5] || "").trim();
const steps = Math.trunc(Number(process.argv[6] || 0)) || 0;

const storageRoot = screenshotPath
  ? path.resolve(path.dirname(screenshotPath))
  : path.resolve(process.cwd(), ".chat", "kindle");
const profileDir = path.join(storageRoot, "chrome-profile");
const statePath = path.join(storageRoot, "chrome-state.json");
const STATE_VERSION = 1;
fs.mkdirSync(storageRoot, { recursive: true });

const CHROME_CANDIDATES = [
  process.env.KINDLE_CHROME,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
].filter(Boolean);
const chromePath = CHROME_CANDIDATES.find((candidate) =>
  fs.existsSync(candidate)
);

const userAgent =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) " +
  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

// The /kindle command needs a visible window for Amazon sign-in.  The
// kindle_to_pdf CLI sets KINDLE_HEADLESS=1 to run the same driver without a
// window once the shared profile is already signed in.
const headless = /^(?:1|true|yes|on)$/i.test(
  String(process.env.KINDLE_HEADLESS || "").trim()
);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function finish(payload) {
  console.log(`RESULT ${JSON.stringify(payload)}`);
  process.exit(0);
}

function fail(message) {
  finish({ ok: false, error: String(message || "Unknown Kindle reader error") });
}

function readState() {
  try {
    const data = JSON.parse(fs.readFileSync(statePath, "utf8"));
    return data && typeof data === "object" ? data : null;
  } catch {
    return null;
  }
}

function writeState(value) {
  fs.writeFileSync(statePath, JSON.stringify(value, null, 2));
}

function removeState() {
  try {
    fs.unlinkSync(statePath);
  } catch {
    /* already gone */
  }
}

function chromePidsForProfile() {
  try {
    const output = execFileSync("ps", ["-axo", "pid=,command="], {
      encoding: "utf8",
      timeout: 5000,
    });
    const needle = `--user-data-dir=${profileDir}`;
    const pids = new Set();
    for (const line of output.split("\n")) {
      const match = line.trim().match(/^(\d+)\s+(.*)$/);
      if (!match) continue;
      if (!match[2].includes(needle)) continue;
      pids.add(Number(match[1]));
    }
    return [...pids];
  } catch {
    return [];
  }
}

function killProfileChrome() {
  // A previous run can leave its Chrome process (or helpers) alive while the
  // state file is gone. Starting another Chrome against the same profile then
  // fails or crashes, so clean up every process using this profile first.
  const pids = chromePidsForProfile();
  if (pids.length) {
    for (const pid of pids) {
      try {
        process.kill(pid, "SIGTERM");
      } catch {
        /* already exited */
      }
    }
    try {
      execFileSync("sleep", ["0.6"]);
    } catch {
      /* best effort */
    }
    for (const pid of pids) {
      try {
        process.kill(pid, "SIGKILL");
      } catch {
        /* already exited */
      }
    }
  }
  // Chrome can leave these behind even after its process exits; a stale lock
  // makes the next launch fail. Remove them whether or not a process matched.
  for (const name of ["SingletonLock", "SingletonSocket", "SingletonCookie"]) {
    try {
      fs.unlinkSync(path.join(profileDir, name));
    } catch {
      /* not present */
    }
  }
}

function stopChrome(state) {
  const pid = Number(state?.pid || 0);
  if (pid) {
    try {
      process.kill(pid, "SIGTERM");
    } catch {
      /* already exited */
    }
    setTimeout(() => {
      try {
        process.kill(pid, "SIGKILL");
      } catch {
        /* already exited */
      }
    }, 800).unref();
  }
  killProfileChrome();
  removeState();
}

async function cdpAlive(port) {
  if (!port) return false;
  try {
    const response = await fetch(`http://127.0.0.1:${port}/json/version`, {
      signal: AbortSignal.timeout(1200),
    });
    return response.ok;
  } catch {
    return false;
  }
}

async function findFreePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      const port = typeof address === "object" && address ? address.port : 0;
      server.close(() => resolve(port));
    });
  });
}

async function startChrome() {
  if (!chromePath) throw new Error("Google Chrome was not found");
  killProfileChrome();
  const port = await findFreePort();
  if (!port) throw new Error("Could not allocate a Chrome debugging port");
  const chromeArgs = [
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${profileDir}`,
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-blink-features=AutomationControlled",
    "--exclude-switches=enable-automation",
    "--disable-infobars",
    "--disable-notifications",
    "--disable-popup-blocking",
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
    "--lang=en-US",
    "--accept-lang=en-US,en",
    `--user-agent=${userAgent}`,
    "--window-size=1400,2000",
    "--new-window",
  ];
  if (headless) {
    chromeArgs.push("--headless=new", "--hide-scrollbars");
  }
  chromeArgs.push("about:blank");
  const child = spawn(chromePath, chromeArgs, {
    detached: true,
    stdio: "ignore",
  });
  child.unref();
  for (let i = 0; i < 150; i += 1) {
    if (await cdpAlive(port)) break;
    await sleep(100);
  }
  if (!(await cdpAlive(port))) {
    try {
      process.kill(child.pid, "SIGKILL");
    } catch {
      /* already exited */
    }
    throw new Error("Chrome did not start");
  }
  writeState({
    version: STATE_VERSION,
    port,
    pid: child.pid,
    profile: profileDir,
    asin: "",
    started_at: Date.now(),
  });
  return { port, pid: child.pid };
}

async function ensureChrome() {
  const state = readState();
  if (state && Number(state.version) === STATE_VERSION) {
    if (state.port && (await cdpAlive(Number(state.port)))) {
      return state;
    }
    removeState();
  }
  return startChrome();
}

async function connect(port) {
  let listResponse;
  for (let i = 0; i < 50; i += 1) {
    try {
      listResponse = await fetch(`http://127.0.0.1:${port}/json/list`, {
        signal: AbortSignal.timeout(1500),
      });
      if (listResponse.ok) break;
    } catch {
      /* not ready yet */
    }
    await sleep(100);
  }
  if (!listResponse?.ok) throw new Error("Could not reach Chrome DevTools");
  const targets = await listResponse.json();
  const pages = targets.filter((target) => target.type === "page");
  let page =
    pages.find((target) => target.url === "about:blank") ||
    pages[pages.length - 1];
  if (!page) {
    const created = await fetch(
      `http://127.0.0.1:${port}/json/new?about:blank`,
      { method: "PUT" }
    );
    page = await created.json();
  }
  if (!page?.webSocketDebuggerUrl) throw new Error("No Chrome page target");
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let nextId = 0;
  const pending = new Map();
  ws.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    if (!message.id || !pending.has(message.id)) return;
    const handler = pending.get(message.id);
    pending.delete(message.id);
    if (message.error) handler.reject(new Error(JSON.stringify(message.error)));
    else handler.resolve(message.result);
  });
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, { once: true });
    ws.addEventListener("error", reject, { once: true });
  });
  const send = (method, params = {}, timeoutMs = 30000) =>
    new Promise((resolve, reject) => {
      const id = ++nextId;
      const timer = setTimeout(() => {
        pending.delete(id);
        reject(new Error(`CDP timeout after ${timeoutMs}ms: ${method}`));
      }, timeoutMs);
      pending.set(id, {
        resolve: (value) => {
          clearTimeout(timer);
          resolve(value);
        },
        reject: (error) => {
          clearTimeout(timer);
          reject(error);
        },
      });
      try {
        ws.send(JSON.stringify({ id, method, params }));
      } catch (error) {
        clearTimeout(timer);
        pending.delete(id);
        reject(error);
      }
    });
  return { ws, send };
}

async function evaluate(send, expression) {
  let lastError = null;
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      const result = await send("Runtime.evaluate", {
        expression,
        returnByValue: true,
        awaitPromise: true,
      });
      if (result?.exceptionDetails) {
        throw new Error(
          result.exceptionDetails.text || "Page evaluation failed"
        );
      }
      return result?.result?.value;
    } catch (error) {
      lastError = error;
      await sleep(1000);
    }
  }
  throw lastError || new Error("Page evaluation failed");
}

async function navigate(send, url) {
  await send("Page.enable");
  await send("Page.navigate", { url });
  for (let i = 0; i < 120; i += 1) {
    await sleep(250);
    try {
      const ready = await evaluate(send, "document.readyState");
      if (ready === "complete") break;
    } catch {
      /* navigation may briefly destroy the context */
    }
  }
  await sleep(2500);
}

const PAGE_STATE_EXPRESSION = `(() => {
  const body = document.body;
  const text = body ? (body.innerText || "") : "";
  // Kindle renders the "Location N of M · P%" footer as DOM text. Read it
  // directly so callers can track progress and detect the last page without
  // depending on OCR of the screenshot.
  const footerMatch = text.match(
    /Location\\s+([\\d,]+)\\s+of\\s+([\\d,]+)(?:\\D{0,8}(\\d{1,3})\\s*%)?/i
  );
  const tail = text.slice(-4000);
  const endOfBook = /end of (?:the )?book|you(?:'|’)?ve (?:reached|finished) (?:the )?(?:end|book)|you have (?:reached|finished) (?:the )?(?:end|book)|no more pages|back to (?:the )?(?:beginning|start)/i.test(tail);
  const numberOf = (value) => {
    const parsed = Number(String(value || "").replace(/,/g, ""));
    return Number.isFinite(parsed) ? parsed : null;
  };
  const canvases = Array.from(document.querySelectorAll("canvas"));
  const bigCanvas = canvases.some((canvas) => {
    const rect = canvas.getBoundingClientRect();
    return rect.width > 300 && rect.height > 300;
  });
  const reader = Boolean(document.querySelector(
    "#kindle-reader, .kr-renderer, [data-testid='kindle-reader'], #reader-container"
  )) || bigCanvas;
  const login = /\\/ap\\/signin|\\/ap\\/cvf|enter your mobile number|mobile number|verification code|two-step verification/i.test(
    location.href + "\\n" + text.slice(0, 5000)
  ) || (
    !reader &&
    /\\bsign[ -]?in\\b|create (?:your )?amazon account|kindle sign-in/i.test(
      text.slice(0, 5000)
    )
  );
  // Amazon hides the page-turn chevrons at the first and last page.  They
  // only appear while the pointer is over the page, so callers hover first
  // and then use these flags as the authoritative page boundary signal.
  const pageTurnArea = (selector) => {
    const element = document.querySelector(selector);
    if (!element) return false;
    const rect = element.getBoundingClientRect();
    if (rect.width < 4 || rect.height < 4) return false;
    if (typeof element.checkVisibility === "function") {
      return element.checkVisibility({
        checkOpacity: true,
        checkVisibilityCSS: true,
      });
    }
    const style = getComputedStyle(element);
    return style.display !== "none" &&
      style.visibility !== "hidden" &&
      Number(style.opacity || 1) > 0;
  };
  return {
    url: location.href,
    title: document.title,
    text: text.slice(0, 3000),
    reader,
    login,
    footer: footerMatch ? footerMatch[0] : "",
    location: footerMatch ? numberOf(footerMatch[1]) : null,
    total: footerMatch ? numberOf(footerMatch[2]) : null,
    displayed_percent: footerMatch ? numberOf(footerMatch[3]) : null,
    end_of_book: endOfBook,
    has_previous: pageTurnArea(".kr-chevron-container-left"),
    has_next: pageTurnArea(".kr-chevron-container-right"),
  };
})()`;

const PAGE_ARROW_EXPRESSION = `(() => {
  const locate = (selector) => {
    const element = document.querySelector(selector);
    if (!element) return null;
    const rect = element.getBoundingClientRect();
    if (rect.width < 4 || rect.height < 4) return null;
    if (typeof element.checkVisibility === "function") {
      if (!element.checkVisibility({
        checkOpacity: true,
        checkVisibilityCSS: true,
      })) return null;
    } else {
      const style = getComputedStyle(element);
      if (style.display === "none" || style.visibility === "hidden") return null;
      if (Number(style.opacity || 1) <= 0) return null;
    }
    return {
      x: rect.left + rect.width / 2,
      y: rect.top + rect.height / 2,
      width: rect.width,
      height: rect.height,
    };
  };
  return {
    previous: locate(".kr-chevron-container-left"),
    next: locate(".kr-chevron-container-right"),
  };
})()`;

const CLIP_EXPRESSION = `(() => {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const candidates = [
    document.querySelector("#kindle-reader"),
    document.querySelector(".kr-renderer"),
    document.querySelector("#reader-container"),
    ...document.querySelectorAll("canvas"),
  ].filter(Boolean);
  let best = null;
  for (const element of candidates) {
    const rect = element.getBoundingClientRect();
    const left = Math.max(0, rect.left);
    const top = Math.max(0, rect.top);
    const right = Math.min(vw, rect.right);
    const bottom = Math.min(vh, rect.bottom);
    const width = Math.max(0, right - left);
    const height = Math.max(0, bottom - top);
    if (width < 200 || height < 200) continue;
    const area = width * height;
    if (!best || area > best.area) {
      best = { x: left, y: top, width, height, area };
    }
  }
  if (!best) best = { x: 0, y: 0, width: vw, height: vh, area: vw * vh };
  return best;
})()`;

async function capturePage(send) {
  // Move the pointer away from the page-turn chevrons so hover-only arrows
  // never end up inside the saved snapshot.
  await unhoverPage(send);
  const clip = await evaluate(send, CLIP_EXPRESSION);
  const payload = {
    format: "png",
    fromSurface: true,
    captureBeyondViewport: false,
    clip: {
      x: Math.max(0, clip.x),
      y: Math.max(0, clip.y),
      width: Math.max(1, clip.width),
      height: Math.max(1, clip.height),
      scale: 2,
    },
  };
  const result = await send("Page.captureScreenshot", payload, 60000);
  if (!result?.data) throw new Error("Chrome returned no screenshot");
  fs.writeFileSync(screenshotPath, Buffer.from(result.data, "base64"));
  return { clip };
}

function readerAtEnd(state) {
  return Boolean(
    state?.end_of_book ||
      (state?.displayed_percent !== null &&
        state?.displayed_percent !== undefined &&
        Number(state.displayed_percent) >= 100) ||
      (state?.location !== null &&
        state?.location !== undefined &&
        Number(state.total) > 0 &&
        Number(state.location) >= Number(state.total))
  );
}

function pageStateKey(state) {
  return JSON.stringify([
    state?.location ?? null,
    state?.total ?? null,
    state?.displayed_percent ?? null,
    Boolean(state?.end_of_book),
    String(state?.text || "").slice(0, 1000),
  ]);
}

async function settlePage(send, timeoutMs = 4000) {
  // A screenshot must show a rendered page, not a half-finished page-turn
  // animation. Wait until the footer and visible text stop changing.
  let lastKey = null;
  let stable = 0;
  let state = null;
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    state = await evaluate(send, PAGE_STATE_EXPRESSION);
    const key = pageStateKey(state);
    if (key === lastKey) {
      stable += 1;
      if (stable >= 2) return state;
    } else {
      lastKey = key;
      stable = 0;
    }
    await sleep(250);
  }
  return state || (await evaluate(send, PAGE_STATE_EXPRESSION));
}

async function dispatchArrow(send, key) {
  const isNext = key === "ArrowRight";
  const code = isNext ? 39 : 37;
  const clip = await evaluate(send, CLIP_EXPRESSION);
  await send("Input.dispatchMouseEvent", {
    type: "mousePressed",
    x: Math.round(clip.x + clip.width / 2),
    y: Math.round(clip.y + clip.height / 2),
    button: "left",
    clickCount: 1,
  });
  await send("Input.dispatchMouseEvent", {
    type: "mouseReleased",
    x: Math.round(clip.x + clip.width / 2),
    y: Math.round(clip.y + clip.height / 2),
    button: "left",
    clickCount: 1,
  });
  const base = {
    key,
    code: key,
    windowsVirtualKeyCode: code,
    nativeVirtualKeyCode: code,
  };
  await send("Input.dispatchKeyEvent", {
    type: "keyDown",
    ...base,
  });
  await send("Input.dispatchKeyEvent", {
    type: "keyUp",
    ...base,
  });
}

async function dispatchMouse(send, type, x, y, pressed = false) {
  await send("Input.dispatchMouseEvent", {
    type,
    x: Math.round(x),
    y: Math.round(y),
    button: type === "mouseMoved" ? "none" : "left",
    buttons: pressed ? 1 : 0,
    clickCount: type === "mouseMoved" ? 0 : 1,
  });
}

async function hoverPage(send) {
  const clip = await evaluate(send, CLIP_EXPRESSION);
  await dispatchMouse(
    send,
    "mouseMoved",
    clip.x + clip.width / 2,
    clip.y + clip.height / 2
  );
  await sleep(250);
}

async function unhoverPage(send) {
  await dispatchMouse(send, "mouseMoved", 1, 1);
  await sleep(200);
}

async function readPageArrows(send) {
  // Kindle only reveals the chevrons while the pointer is over the page, so
  // hover first and read the live rectangles used for a trusted mouse click.
  await hoverPage(send);
  return (
    (await evaluate(send, PAGE_ARROW_EXPRESSION)) || {
      previous: null,
      next: null,
    }
  );
}

async function clickPageArrow(send, arrow) {
  await dispatchMouse(send, "mouseMoved", arrow.x, arrow.y);
  await sleep(150);
  await dispatchMouse(send, "mousePressed", arrow.x, arrow.y, true);
  await sleep(60);
  await dispatchMouse(send, "mouseReleased", arrow.x, arrow.y);
}

async function pressArrow(
  send,
  key,
  settleMs = 2600,
  expectedLocation = null
) {
  const side = key === "ArrowRight" ? "next" : "previous";
  const before = await evaluate(send, PAGE_STATE_EXPRESSION);
  const beforeKey = pageStateKey(before);
  const arrows = await readPageArrows(send);
  let usedArrow = false;

  if (arrows[side]) {
    await clickPageArrow(send, arrows[side]);
    usedArrow = true;
  } else if (!arrows.previous && !arrows.next) {
    // The chevron areas are missing altogether (an older reader build or a
    // scrolling-mode book). Keep the trusted key fallback for that case.
    await dispatchArrow(send, key);
  } else {
    // The opposite chevron is present but this direction's chevron is not:
    // the reader is on the first or last page of the book.
    return {
      state: await settlePage(send),
      turned: false,
      used_arrow: false,
      at_boundary: true,
    };
  }

  if (expectedLocation === null || expectedLocation === undefined) {
    await sleep(settleMs);
    const state = await settlePage(send);
    return {
      state,
      turned: pageStateKey(state) !== beforeKey,
      used_arrow: usedArrow,
      at_boundary: false,
    };
  }

  // A fixed sleep can capture the old page or skip past a page if Chrome is
  // slow. Instead wait until the footer reports that the page actually
  // advanced, then wait for rendering to settle. If a click was dropped,
  // retry the same turn once before giving up.
  let state = null;
  for (let attempt = 0; attempt < 2; attempt += 1) {
    const deadline = Date.now() + (attempt === 0 ? 9000 : 5000);
    while (Date.now() < deadline) {
      state = await evaluate(send, PAGE_STATE_EXPRESSION);
      if (readerAtEnd(state)) {
        await sleep(350);
        return {
          state: await settlePage(send),
          turned: true,
          used_arrow: usedArrow,
          at_boundary: false,
        };
      }
      if (state.location !== null && state.location !== undefined) {
        const advanced =
          key === "ArrowRight"
            ? Number(state.location) > Number(expectedLocation)
            : Number(state.location) < Number(expectedLocation);
        const wrapped =
          key === "ArrowRight"
            ? Number(state.location) < Number(expectedLocation)
            : Number(state.location) > Number(expectedLocation);
        if (advanced || wrapped) {
          await sleep(500);
          return {
            state: await settlePage(send),
            turned: true,
            used_arrow: usedArrow,
            at_boundary: false,
          };
        }
      }
      await sleep(250);
    }
    if (state && readerAtEnd(state)) break;
    if (usedArrow) {
      const retryArrows = await readPageArrows(send);
      if (!retryArrows[side]) break;
      await clickPageArrow(send, retryArrows[side]);
    } else {
      await dispatchArrow(send, key);
    }
  }
  await sleep(500);
  state = await settlePage(send);
  return {
    state,
    turned: pageStateKey(state) !== beforeKey,
    used_arrow: usedArrow,
    at_boundary: false,
  };
}

async function turnPages(send, count) {
  const total = Math.abs(Math.trunc(count));
  if (!total) return;
  const key = count > 0 ? "ArrowRight" : "ArrowLeft";
  for (let index = 0; index < total; index += 1) {
    await pressArrow(send, key, index === total - 1 ? 1800 : 900);
  }
}

async function waitForTocItems(send, timeoutMs = 6000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const ready = await evaluate(
      send,
      `Boolean(document.querySelector("button.toc-item-button"))`
    );
    if (ready) return true;
    await sleep(300);
  }
  return false;
}

async function goToBeginning(send) {
  const hasTocItems = await evaluate(
    send,
    `Boolean(document.querySelector("button.toc-item-button"))`
  );
  if (!hasTocItems) {
    const opened = await evaluate(
      send,
      `(() => {
        const button = Array.from(document.querySelectorAll("ion-button"))
          .find((element) => element.getAttribute("aria-label") === "Table of Contents");
        if (!button) return false;
        button.click();
        return true;
      })()`
    );
    if (!opened) throw new Error("Could not open the Kindle table of contents");
    if (!(await waitForTocItems(send))) {
      throw new Error("The Kindle table of contents did not appear");
    }
  }
  const clicked = await evaluate(
    send,
    `(() => {
      const buttons = Array.from(document.querySelectorAll("button.toc-item-button"));
      // Always start from the first entry. The old code preferred a
      // "Title Page" entry, which skips a cover and makes snapshot page 1
      // differ from the book's real page 1.
      const target = buttons[0];
      if (!target) return false;
      target.click();
      return true;
    })()`
  );
  if (!clicked) throw new Error("The Kindle table of contents has no entries");
  await sleep(2200);
  const escape = {
    key: "Escape",
    code: "Escape",
    windowsVirtualKeyCode: 27,
    nativeVirtualKeyCode: 27,
  };
  await send("Input.dispatchKeyEvent", { type: "keyDown", ...escape });
  await send("Input.dispatchKeyEvent", { type: "keyUp", ...escape });
  await sleep(800);

  // The first TOC entry is usually page 1, but Kindle sometimes lands a few
  // pages later. Hover the page and keep clicking its left chevron; when the
  // chevron disappears the reader is at the true first page. This also
  // handles books whose cover is not listed in the table of contents.
  let state = await settlePage(send);
  let atStart = false;
  for (let attempt = 0; attempt < 500; attempt += 1) {
    if (state.location !== null && Number(state.location) <= 1) {
      atStart = true;
      break;
    }
    const outcome = await pressArrow(send, "ArrowLeft", 1600);
    state = outcome.state;
    if (!outcome.turned) {
      atStart = true;
      break;
    }
  }
  await sleep(500);
  await hoverPage(send);
  return { state: await settlePage(send), at_start: atStart };
}

async function main() {
  if (!asin && action !== "close") {
    fail("Missing Kindle ASIN");
    return;
  }
  if (action === "close") {
    stopChrome(readState());
    finish({ ok: true, status: "closed" });
    return;
  }
  if (!screenshotPath && action !== "turn" && action !== "navigate") {
    fail("Missing screenshot path");
    return;
  }

  const state = await ensureChrome();
  const { send } = await connect(Number(state.port));
  await send("Page.enable");
  // Only the initial open brings Chrome to the front so the user can complete
  // Amazon sign-in / mobile verification. Page turns and captures stay in the
  // background; focus emulation keeps the reader responsive while Chrome is
  // behind other windows.
  if (action === "open") {
    await send("Page.bringToFront");
  }
  try {
    await send("Emulation.setFocusEmulationEnabled", { enabled: true });
  } catch {
    /* older Chrome builds may not expose focus emulation */
  }

  const targetUrl = `https://read.amazon.com/?asin=${encodeURIComponent(asin)}`;
  const current = readState() || state;
  const mustNavigate =
    action === "open" ||
    action === "navigate" ||
    action === "restart" ||
    String(current.asin || "") !== asin ||
    !/read\.amazon\.com/i.test(String(current.url || ""));

  if (mustNavigate) {
    await navigate(send, targetUrl);
    writeState({ ...(readState() || state), asin, url: targetUrl });
  } else {
    await sleep(800);
  }

  let pageState = await evaluate(send, PAGE_STATE_EXPRESSION);
  if (action === "open" || action === "navigate" || action === "restart") {
    if (action === "restart") {
      if (pageState.login && !pageState.reader) {
        finish({
          ok: true,
          status: "login_required",
          url: pageState.url,
          title: pageState.title,
        });
        return;
      }
      const begun = await goToBeginning(send);
      pageState = begun.state;
      writeState({
        ...(readState() || state),
        asin,
        url: pageState.url,
        last_location: pageState.location,
        start_location: pageState.location,
        start_total: pageState.total,
        at_start: begun.at_start,
      });
      finish({
        ok: true,
        status: pageState.login && !pageState.reader
          ? "login_required"
          : pageState.reader
            ? "ready"
            : "loading",
        url: pageState.url,
        title: pageState.title,
        location: pageState.location,
        total: pageState.total,
        displayed_percent: pageState.displayed_percent,
        footer: pageState.footer,
        end_of_book: pageState.end_of_book,
        has_previous: pageState.has_previous,
        has_next: pageState.has_next,
        start_location: pageState.location,
        start_total: pageState.total,
        at_start: begun.at_start,
      });
      return;
    }
    finish({
      ok: true,
      status: pageState.login && !pageState.reader
        ? "login_required"
        : pageState.reader
          ? "ready"
          : "loading",
      url: pageState.url,
      title: pageState.title,
    });
    return;
  }

  if (pageState.login && !pageState.reader) {
    finish({
      ok: true,
      status: "login_required",
      url: pageState.url,
      message:
        "Amazon is waiting for sign-in or verification in the Chrome window.",
    });
    return;
  }

  let turned = true;
  let usedArrow = false;
  if (steps) {
    await turnPages(send, steps);
    pageState = await evaluate(send, PAGE_STATE_EXPRESSION);
    if (pageState.login && !pageState.reader) {
      finish({ ok: true, status: "login_required", url: pageState.url });
      return;
    }
  } else if (direction === "next" || direction === "previous") {
    const before = await evaluate(send, PAGE_STATE_EXPRESSION);
    const outcome = await pressArrow(
      send,
      direction === "next" ? "ArrowRight" : "ArrowLeft",
      2600,
      before.location
    );
    pageState = outcome.state;
    turned = outcome.turned;
    usedArrow = outcome.used_arrow;
    if (pageState.login && !pageState.reader) {
      finish({ ok: true, status: "login_required", url: pageState.url });
      return;
    }
  }

  if (action === "turn") {
    writeState({
      ...(readState() || state),
      asin,
      url: pageState.url,
      last_location: pageState.location,
      last_turn_at: Date.now(),
    });
    finish({
      ok: true,
      status: "turned",
      url: pageState.url,
      location: pageState.location,
      total: pageState.total,
      displayed_percent: pageState.displayed_percent,
      end_of_book: pageState.end_of_book,
      has_previous: pageState.has_previous,
      has_next: pageState.has_next,
      turned,
      used_arrow: usedArrow,
    });
    return;
  }

  const captured = await capturePage(send);
  writeState({
    ...(readState() || state),
    asin,
    url: pageState.url,
    last_location: pageState.location,
    last_capture_at: Date.now(),
  });
  finish({
    ok: true,
    status: "ready",
    screenshot: screenshotPath,
    url: pageState.url,
    title: pageState.title,
    clip: captured.clip,
    footer: pageState.footer,
    location: pageState.location,
    total: pageState.total,
    displayed_percent: pageState.displayed_percent,
    end_of_book: pageState.end_of_book,
    has_previous: pageState.has_previous,
    has_next: pageState.has_next,
    turned,
    used_arrow: usedArrow,
  });
}

main().catch((error) => fail(error?.message || error));
