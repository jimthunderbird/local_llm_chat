#!/usr/bin/env node
/*
 * Search Google AI Mode directly through its URL:
 *
 *   https://www.google.com/search?udm=50&q=<encoded prompt>
 *
 * Google sometimes answers a headless browser with its robot/unusual-traffic
 * page. This script applies browser-stealth patches and retries several
 * routes (www / ncr primer / home primer / regional Google domains) before
 * giving up. It streams every step as a "STEP " line and finishes with
 * "RESULT <json>". There is no page-link or Exa fallback.
 */
"use strict";

const { spawn } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

const question = String(process.argv[2] || "").trim();
const screenshotPath = String(process.argv[3] || "").trim();
const imagePath = String(process.argv[5] || "").trim();
const imageMode = Boolean(imagePath);
if ((!question && !imagePath) || !screenshotPath) {
  console.log(JSON.stringify({ ok: false, error: "missing question or screenshot path" }));
  process.exit(0);
}

const CHROME_CANDIDATES = [
  process.env.GOOGLE_AI_CHROME,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
].filter(Boolean);
const chromePath = CHROME_CANDIDATES.find((candidate) => fs.existsSync(candidate));
if (!chromePath) {
  console.log(JSON.stringify({ ok: false, error: "Google Chrome was not found" }));
  process.exit(0);
}

const encodedPrompt = encodeURIComponent(question);
const storageRoot = path.dirname(screenshotPath);
const profileDir = path.join(storageRoot, "chrome-profile");
const statePath = path.join(storageRoot, "chrome-state.json");
const lockPath = path.join(storageRoot, "chrome.lock");
const CHROME_STATE_VERSION = 2;
fs.mkdirSync(storageRoot, { recursive: true });

const userAgent =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) " +
  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
const captureScreenshotEnabled = process.env.GOOGLE_AI_SCREENSHOT === "1";
const forceNewThread = String(process.argv[4] || "auto") === "new";
const AI_THREAD_TTL_MS = 30 * 60 * 1000;
const wantsImages =
  imageMode ||
  /\b(?:images?|photos?|pictures?)\b/i.test(question) ||
  (
    /^\s*(?:tell me about|what is|what are|who is|who was|describe|where is|show me)\b/i.test(question) &&
    !/\b(?:code|function|algorithm|python|javascript|rust|golang|php|sql|error|stock|price|news|translate|math|equation)\b/i.test(question)
  );

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const steps = [];
let finished = false;
let watchdogId = null;
let chromeReused = false;
let chromePort = 0;

function step(message) {
  const numbered = `${steps.length + 1}. ${message}`;
  steps.push(numbered);
  console.log(`STEP ${numbered}`);
}

function readChromeState() {
  try {
    const data = JSON.parse(fs.readFileSync(statePath, "utf8"));
    return data && typeof data === "object" ? data : null;
  } catch {
    return null;
  }
}

function removeChromeState() {
  try {
    fs.unlinkSync(statePath);
  } catch {
    /* already gone */
  }
}

function updateChromeState(partial) {
  const current = readChromeState() || {};
  fs.writeFileSync(
    statePath,
    JSON.stringify({ ...current, ...partial }, null, 2)
  );
}

function stopChromeProcess(state) {
  const pid = Number(state?.pid || 0);
  if (!pid) return;
  try {
    process.kill(pid, "SIGKILL");
  } catch {
    /* already exited */
  }
  removeChromeState();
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
    const server = require("net").createServer();
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      const port = typeof address === "object" && address ? address.port : 0;
      server.close(() => resolve(port));
    });
  });
}

async function startPersistentChrome() {
  const port = await findFreePort();
  if (!port) throw new Error("Could not allocate a Chrome debugging port");
  const child = spawn(
    chromePath,
    [
      "--headless=new",
      `--remote-debugging-port=${port}`,
      `--user-data-dir=${profileDir}`,
      "--no-first-run",
      "--no-default-browser-check",
      "--disable-gpu",
      "--no-sandbox",
      "--disable-blink-features=AutomationControlled",
      "--exclude-switches=enable-automation",
      "--disable-infobars",
      "--disable-notifications",
      "--disable-popup-blocking",
      "--disable-dev-shm-usage",
      "--disable-background-timer-throttling",
      "--disable-renderer-backgrounding",
      "--disable-backgrounding-occluded-windows",
      "--lang=en-US",
      "--accept-lang=en-US,en",
      `--user-agent=${userAgent}`,
      "--window-size=1400,2200",
      "about:blank",
    ],
    { detached: true, stdio: "ignore" }
  );
  child.unref();
  chromePort = port;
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
    throw new Error("Persistent Chrome did not start");
  }
  const previous = readChromeState() || {};
  fs.writeFileSync(
    statePath,
    JSON.stringify(
      {
        version: CHROME_STATE_VERSION,
        port,
        pid: child.pid,
        profile: profileDir,
        started_at: Date.now(),
        last_success_route: previous.last_success_route || "",
        last_success_at: Number(previous.last_success_at) || 0,
        ai_thread: null,
      },
      null,
      2
    )
  );
  return { port, reused: false, pid: child.pid };
}

async function ensurePersistentChrome() {
  const state = readChromeState();
  if (state) {
    if (Number(state.version) !== CHROME_STATE_VERSION) {
      step("Persistent Chrome state version changed; restarting Chrome.");
      stopChromeProcess(state);
    } else if (state.port && (await cdpAlive(Number(state.port)))) {
      chromePort = Number(state.port);
      chromeReused = true;
      step(
        `Reusing persistent headless Chrome on port ${state.port} ` +
        `(profile ${state.profile || profileDir}).`
      );
      return { port: chromePort, reused: true };
    } else {
      step("Persistent Chrome state existed but Chrome is not responding; starting a new instance.");
      removeChromeState();
    }
  }
  const started = await startPersistentChrome();
  chromeReused = false;
  step(
    `Started persistent headless Chrome on port ${started.port} ` +
    `(profile ${profileDir}).`
  );
  return started;
}

async function acquireLock() {
  const started = Date.now();
  let announced = false;
  while (Date.now() - started < 140000) {
    try {
      const fd = fs.openSync(lockPath, "wx");
      fs.writeSync(fd, String(process.pid));
      fs.closeSync(fd);
      return true;
    } catch (error) {
      if (error.code !== "EEXIST") throw error;
      try {
        const stat = fs.statSync(lockPath);
        if (Date.now() - stat.mtimeMs > 180000) {
          fs.unlinkSync(lockPath);
          continue;
        }
      } catch {
        continue;
      }
      if (!announced) {
        step("Another Google AI search is using the persistent Chrome; waiting for the lock.");
        announced = true;
      }
      await sleep(500);
    }
  }
  return false;
}

function releaseLock() {
  try {
    fs.unlinkSync(lockPath);
  } catch {
    /* best effort */
  }
}

function finish(payload) {
  if (finished) return;
  finished = true;
  if (watchdogId) clearTimeout(watchdogId);
  releaseLock();
  console.log(
    `RESULT ${JSON.stringify({
      ...payload,
      chrome_reused: chromeReused,
      chrome_port: chromePort,
      steps,
    })}`
  );
}

async function connect(port) {
  const listResponse = await fetch(`http://127.0.0.1:${port}/json/list`);
  const targets = await listResponse.json();
  const page = targets.find((target) => target.type === "page");
  if (!page?.webSocketDebuggerUrl) throw new Error("No page target from Chrome");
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
  const send = (method, params = {}, timeoutMs = 20000) =>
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

async function main() {
  const lockAcquired = await acquireLock();
  if (!lockAcquired) {
    finish({
      ok: false,
      error: "Timed out waiting for the persistent Chrome lock",
    });
    return;
  }
  const chromeInfo = await ensurePersistentChrome();
  const { ws, send } = await connect(chromeInfo.port);
  step(
    chromeInfo.reused
      ? "Connected to the reused persistent Chrome page."
      : "Connected to the new persistent Chrome page."
  );

  const evaluate = async (expression) => {
    const result = await send("Runtime.evaluate", {
      expression,
      returnByValue: true,
      awaitPromise: true,
    });
    if (result.exceptionDetails) {
      throw new Error(result.exceptionDetails.text || "page evaluation failed");
    }
    return result.result?.value;
  };
  const bodyText = async () =>
    String(
      (await evaluate(
        "document.body ? (document.body.innerText || document.body.textContent || '') : ''"
      )) || ""
    );
  const captureScreenshot = async () => {
    try {
      const metrics = await send("Page.getLayoutMetrics");
      const size = metrics.cssContentSize || metrics.contentSize || {};
      const width = Math.max(800, Math.min(Number(size.width) || 1400, 1600));
      const height = Math.max(
        1200,
        Math.min(Number(size.height) || 2200, 9000)
      );
      const capture = await send("Page.captureScreenshot", {
        format: "png",
        captureBeyondViewport: true,
        clip: { x: 0, y: 0, width, height, scale: 1 },
      });
      fs.mkdirSync(path.dirname(screenshotPath), { recursive: true });
      fs.writeFileSync(screenshotPath, Buffer.from(capture.data, "base64"));
      return screenshotPath;
    } catch {
      try {
        const capture = await send("Page.captureScreenshot", { format: "png" });
        fs.mkdirSync(path.dirname(screenshotPath), { recursive: true });
        fs.writeFileSync(screenshotPath, Buffer.from(capture.data, "base64"));
        return screenshotPath;
      } catch {
        return "";
      }
    }
  };

  await send("Page.enable");
  await send("Runtime.enable");
  await send("Network.enable");
  await send("DOM.enable");
  try {
    const blockedUrls = [
      "*.woff", "*.woff2", "*.ttf", "*.otf", "*.mp4", "*.webm",
    ];
    if (!captureScreenshotEnabled && !wantsImages) {
      blockedUrls.push(
        "*.png", "*.jpg", "*.jpeg", "*.gif", "*.webp", "*.svg"
      );
    }
    await send("Network.setBlockedURLs", { urls: blockedUrls });
    step("Blocked image/font/media requests to speed up page loading.");
  } catch {
    step("Could not block non-essential page resources; continuing.");
  }

  // Browser-stealth patches applied before every new document.
  const stealthSource = `
    Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
    Object.defineProperty(navigator, 'languages', { get: () => ['en-US', 'en'] });
    Object.defineProperty(navigator, 'plugins', { get: () => [1, 2, 3, 4, 5] });
    Object.defineProperty(navigator, 'hardwareConcurrency', { get: () => 8 });
    Object.defineProperty(navigator, 'deviceMemory', { get: () => 8 });
    window.chrome = window.chrome || { runtime: {} };
    const originalQuery = window.navigator.permissions && window.navigator.permissions.query;
    if (originalQuery) {
      window.navigator.permissions.query = (parameters) =>
        parameters && parameters.name === 'notifications'
          ? Promise.resolve({ state: Notification.permission })
          : originalQuery(parameters);
    }
    const getParameter = WebGLRenderingContext.prototype.getParameter;
    WebGLRenderingContext.prototype.getParameter = function (parameter) {
      if (parameter === 37445) return 'Intel Inc.';
      if (parameter === 37446) return 'Intel Iris OpenGL Engine';
      return getParameter.call(this, parameter);
    };
  `;
  try {
    await send("Page.addScriptToEvaluateOnNewDocument", { source: stealthSource });
  } catch {
    /* stealth is best-effort */
  }
  try {
    await send("Network.setUserAgentOverride", {
      userAgent,
      acceptLanguage: "en-US,en;q=0.9",
      platform: "MacIntel",
    });
  } catch {
    /* best-effort */
  }
  try {
    await send("Emulation.setLocaleOverride", { locale: "en-US" });
    await send("Emulation.setTimezoneOverride", {
      timezoneId: "America/Los_Angeles",
    });
  } catch {
    /* best-effort */
  }
  step("Applied browser-stealth patches (webdriver, UA, locale, timezone, plugins).");

  let followupMode = false;
  if (!forceNewThread && !imageMode) {
    const state = readChromeState() || {};
    const thread = state.ai_thread || {};
    const recent =
      Boolean(thread.active) &&
      Date.now() - Number(thread.last_activity || 0) < AI_THREAD_TTL_MS;
    if (recent) {
      const snapshot = await pageSnapshot();
      if (
        /udm=50/.test(snapshot.pageUrl) &&
        /AI Mode|AI Overview/i.test(snapshot.text)
      ) {
        if (await hasFollowupInput()) {
          followupMode = true;
          step("Found an active Google AI Mode thread; continuing it.");
        } else {
          step("The saved AI Mode thread has no follow-up input; starting a new thread.");
        }
      } else {
        step("The saved AI Mode page is no longer open; starting a new thread.");
      }
    }
  } else {
    step("Starting a new Google AI Mode thread as requested.");
  }

  if (followupMode) {
    const baselineSnapshot = await pageSnapshot();
    const baselineText = String(baselineSnapshot.text || "");
    const baselineSources = await extractSourceLinks();
    const baselineSourceKeys = new Set(
      baselineSources.map((item) => `${item.url}|${item.title}`)
    );
    const baselineCarousel = wantsImages
      ? await extractCarouselImages({ scroll: false })
      : [];
    const baselineCarouselUrls = new Set(
      baselineCarousel.map((item) => item.url)
    );
    const submitted = await submitFollowup(question);
    let followupWait = null;
    if (submitted) {
      step("Waiting for the follow-up answer to finish streaming.");
      followupWait = await waitForFollowupAnswer(baselineText, question);
    } else {
      step("Could not focus the AI Mode follow-up input; starting a new thread.");
    }

    if (submitted && followupWait?.kind === "stable" && followupWait.newText) {
      step(
        followupWait.complete
          ? "Detected a completion marker for the follow-up answer."
          : "The follow-up answer stabilized; the completion marker was not detected."
      );
      step("Extracting code blocks from the follow-up answer.");
      const codeData = await extractCodeBlocks(followupWait.newText);
      const answerText = String(codeData?.answer || followupWait.newText || "");
      const codeBlocks = Array.isArray(codeData?.blocks) ? codeData.blocks : [];
      step(
        `Captured ${answerText.length} characters with ${codeBlocks.length} code block(s) for the follow-up.`
      );
      step("Extracting new source links from the follow-up answer.");
      const allSources = await extractSourceLinks();
      const newSources = allSources.filter(
        (item) => !baselineSourceKeys.has(`${item.url}|${item.title}`)
      );
      step(`Found ${newSources.length} new source link(s) for the follow-up.`);

      let carouselImages = [];
      if (wantsImages) {
        step("Capturing carousel images for the follow-up answer.");
        const allCarousel = await extractCarouselImages();
        carouselImages = allCarousel.filter(
          (item) => !baselineCarouselUrls.has(item.url)
        );
        step(
          `Captured ${carouselImages.length} new carousel image(s) for the follow-up.`
        );
      }

      let screenshot = "";
      if (captureScreenshotEnabled) {
        step("Capturing a screenshot of the follow-up answer.");
        screenshot = await captureScreenshot();
        step(screenshot ? "Captured the follow-up screenshot." : "Could not capture a screenshot.");
      } else {
        step("Skipped screenshot capture (set GOOGLE_AI_SCREENSHOT=1 to enable).");
      }

      updateChromeState({
        ai_thread: {
          active: true,
          last_activity: Date.now(),
          thread_url: followupWait.pageUrl,
          question,
        },
      });
      ws.close();
      finish({
        ok: true,
        ai_mode_available: true,
        blocked: false,
        followup: true,
        prompt_entered: true,
        page_url: followupWait.pageUrl,
        title: followupWait.title,
        route: "followup",
        screenshot,
        answer_text: answerText,
        answer_complete: Boolean(followupWait.complete),
        code_blocks: codeBlocks,
        sources: newSources,
        carousel_images: carouselImages,
      });
      return;
    }

    if (
      followupWait &&
      (followupWait.kind === "blocked" || followupWait.kind === "unavailable")
    ) {
      const reason =
        followupWait.kind === "blocked"
          ? "AI Mode is not available because Google returned a robot/unusual-traffic page."
          : "AI Mode is not available: Google reports it is not currently available on this device or account.";
      updateChromeState({
        ai_thread: { active: false, last_activity: Date.now() },
      });
      step(reason);
      ws.close();
      finish({
        ok: true,
        ai_mode_available: false,
        blocked: followupWait.kind === "blocked",
        followup: true,
        reason,
        screenshot: "",
      });
      return;
    }

    if (submitted) {
      step("The follow-up did not produce a complete answer; starting a new thread for this question.");
    }
    followupMode = false;
  }


  const consentScript = `(() => {
    const buttons = Array.from(document.querySelectorAll('button, a, [role="button"]'));
    const target = buttons.find((el) => {
      const text = ((el.innerText || el.textContent || '') + ' ' +
        (el.getAttribute('aria-label') || '')).trim();
      return /^(accept all|i agree|agree to all|reject all)$/i.test(text);
    });
    if (target) { target.click(); return true; }
    return false;
  })()`;

  async function dismissConsent() {
    const clicked = await evaluate(consentScript);
    if (clicked) {
      step("Dismissed a Google consent prompt.");
      await sleep(300);
    }
    return clicked;
  }

  async function navigateAndWait(url, timeoutMs = 4000) {
    const before = await evaluate("location.href");
    const navigation = await send("Page.navigate", { url }, 8000);
    const targetLoader = String(navigation?.loaderId || "");
    const started = Date.now();
    while (Date.now() - started < timeoutMs) {
      try {
        const tree = await send("Page.getFrameTree");
        const loaderId = String(tree?.frameTree?.frame?.loaderId || "");
        const state = await evaluate(`({
          href: location.href,
          ready: document.readyState,
          text: (document.body ? (document.body.innerText || document.body.textContent || '') : '')
        })`);
        const hrefChanged = String(state?.href || "") !== String(before || "");
        const loaderChanged = !targetLoader || loaderId === targetLoader;
        if ((hrefChanged || loaderChanged) && (
          state?.ready === "complete" || String(state?.text || "").trim().length > 0
        )) {
          return true;
        }
      } catch {
        /* page is mid-navigation */
      }
      await sleep(120);
    }
    return false;
  }

  async function pageSnapshot() {
    const value = await evaluate(`(() => ({
      href: location.href,
      title: document.title,
      text: (document.querySelector('main') || document.body).innerText || ''
    }))()`);
    const text = String(value?.text || "");
    const href = String(value?.href || "");
    return {
      pageUrl: href,
      title: String(value?.title || ""),
      text,
      blocked:
        /unusual traffic|not a robot|our systems have detected/i.test(text) ||
        /\/sorry\//i.test(href),
      unavailable: /AI Mode is not currently available/i.test(text),
      looksLikeAiMode: /AI Mode|AI Overview/i.test(text),
    };
  }

  async function waitForAttemptOutcome(timeoutMs = 8000) {
    const started = Date.now();
    while (Date.now() - started < timeoutMs) {
      const snapshot = await pageSnapshot();
      if (snapshot.blocked) return { ...snapshot, kind: "blocked" };
      if (snapshot.unavailable) return { ...snapshot, kind: "unavailable" };
      if (snapshot.looksLikeAiMode) return { ...snapshot, kind: "ai_mode" };
      await sleep(180);
    }
    const snapshot = await pageSnapshot();
    return { ...snapshot, kind: "unknown" };
  }

  async function expandShowMore() {
    return Boolean(await evaluate(`(() => {
      const candidates = Array.from(document.querySelectorAll(
        'button, [role="button"], a'
      ));
      const target = candidates.find((el) => {
        const text = (el.innerText || el.textContent || '').trim();
        const aria = (el.getAttribute('aria-label') || '').trim();
        return /^(show more|read more|see more|expand|show all)$/i.test(text) ||
          /show more|read more|see more|expand|show all/i.test(aria);
      });
      if (!target) return false;
      const rect = target.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return false;
      target.click();
      return true;
    })()`));
  }

  async function extractCodeBlocks(baseAnswer = null) {
    const initialAnswer = baseAnswer === null ? null : String(baseAnswer);
    const answerInitializer = initialAnswer === null
      ? "(root.innerText || '')"
      : JSON.stringify(initialAnswer);
    return await evaluate(`(() => {
      const root = document.querySelector('main') || document.body;
      let answer = ${answerInitializer};
      const blocks = [];
      const seen = new Set();
      const nodes = Array.from(root.querySelectorAll('pre, code'));
      for (const node of nodes) {
        if (node.tagName === 'CODE' && node.closest('pre')) continue;
        let text = (node.innerText || node.textContent || '');
        text = text.split('\\r\\n').join('\\n').split('\\r').join('\\n');
        text = text.replace(/[ \t]+$/gm, '').replace(/\\n+$/g, '');
        if (!text) continue;
        if (node.tagName !== 'PRE' && !text.includes('\\n')) continue;
        if (seen.has(text)) continue;
        const className = (
          (node.className || '') + ' ' +
          ((node.querySelector && node.querySelector('code') &&
            node.querySelector('code').className) || '')
        ).toString();
        let language = '';
        const match =
          className.match(/language-([A-Za-z0-9+#._-]+)/i) ||
          className.match(/lang-([A-Za-z0-9+#._-]+)/i);
        if (match) language = match[1].toLowerCase();
        if (!language) {
          language = String(
            node.getAttribute('data-language') ||
            node.getAttribute('data-lang') || ''
          ).toLowerCase();
        }
        const at = answer.indexOf(text);
        if (at < 0) continue;
        seen.add(text);
        const placeholder = '[[GOOGLE_AI_CODE_BLOCK_' + blocks.length + ']]';
        answer = answer.slice(0, at) + placeholder + answer.slice(at + text.length);
        blocks.push({ text, language });
        if (blocks.length >= 20) break;
      }
      return { answer, blocks };
    })()`);
  }

  async function extractCarouselImages({ scroll = true } = {}) {
    if (scroll) {
      await evaluate(
        "window.scrollTo(0, document.body.scrollHeight); " +
        "document.querySelectorAll('main,[role=main],div').forEach((el) => {" +
        "if (el.scrollHeight > el.clientHeight + 50) el.scrollTop = el.scrollHeight;" +
        "});"
      );
      await sleep(800);
    }
    return await evaluate(`(() => {
      const root = document.querySelector('main') || document.body;
      const output = [];
      const seen = new Set();
      const add = (url, title, source) => {
        const value = String(url || '').trim();
        if (!value || !(
          value.startsWith('http://') || value.startsWith('https://')
        )) return;
        if (seen.has(value)) return;
        seen.add(value);
        output.push({
          url: value,
          title: String(title || 'Image').trim().slice(0, 200),
          source: String(source || '').trim(),
        });
      };
      for (const img of root.querySelectorAll('img')) {
        const rect = img.getBoundingClientRect();
        if (rect.width < 80 || rect.height < 50) continue;
        const srcset = String(img.getAttribute('srcset') || '').trim();
        const srcsetUrl = srcset ? srcset.split(',')[0].trim().split(' ')[0] : '';
        const url = img.currentSrc || img.src ||
          img.getAttribute('data-src') || srcsetUrl;
        const source = img.closest('a') ? img.closest('a').href : '';
        add(url, img.alt || img.title || '', source);
      }
      for (const element of root.querySelectorAll('*')) {
        const background = getComputedStyle(element).backgroundImage || '';
        if (!background.includes('url(')) continue;
        const rect = element.getBoundingClientRect();
        if (rect.width < 80 || rect.height < 50) continue;
        const start = background.indexOf('url(') + 4;
        let end = background.indexOf(')', start);
        if (end < 0) continue;
        let url = background.slice(start, end).trim();
        url = url.replace(/^["']/, '').replace(/["']$/, '');
        add(
          url,
          element.getAttribute('aria-label') ||
            element.getAttribute('title') || '',
          element.closest('a') ? element.closest('a').href : ''
        );
      }
      return output.slice(0, 12);
    })()`);
  }

  async function extractSourceLinks() {
    return await evaluate(`(() => {
      const root = document.querySelector('[role="main"]') ||
        document.querySelector('main') || document.body;
      const anchors = Array.from(root.querySelectorAll('a[href]'));
      const output = [];
      const seen = new Set();
      for (const anchor of anchors) {
        const href = String(anchor.href || '');
        const rawTitle = (
          anchor.innerText || anchor.textContent ||
          anchor.getAttribute('aria-label') || ''
        ).trim();
        if (!href || !(
          href.startsWith('http://') || href.startsWith('https://')
        )) continue;
        if (!rawTitle || rawTitle.length < 2 || rawTitle.length > 200) continue;
        if (/^[0-9]{1,2}:[0-9]{2}$/.test(rawTitle)) continue;
        if (/^[0-9]+$/.test(rawTitle)) continue;
        let hostname = '';
        try { hostname = new URL(href).hostname.toLowerCase(); } catch {}
        if (
          hostname === 'myactivity.google.com' ||
          hostname === 'policies.google.com' ||
          hostname === 'support.google.com' ||
          hostname === 'accounts.google.com'
        ) continue;
        const isGoogle = hostname === 'google.com' ||
          hostname.endsWith('.google.com') ||
          hostname.includes('gstatic') ||
          hostname.includes('googleusercontent') ||
          hostname.includes('googleapis');
        if (isGoogle && !href.includes('/goto?url=')) continue;
        const key = href + '|' + rawTitle;
        if (seen.has(key)) continue;
        seen.add(key);
        output.push({ title: rawTitle, url: href });
        if (output.length >= 12) break;
      }
      return output;
    })()`);
  }

  async function hasFollowupInput() {
    return Boolean(await evaluate(`(() => {
      const selectors = [
        'textarea[aria-label="Ask anything"]',
        'textarea[placeholder="Ask anything"]',
        'textarea[aria-label*="follow" i]',
        'textarea[placeholder*="follow" i]',
        '[contenteditable="true"][aria-label*="Ask anything" i]'
      ];
      const elements = selectors.flatMap((selector) =>
        Array.from(document.querySelectorAll(selector))
      );
      return elements.some((element) => {
        const rect = element.getBoundingClientRect();
        return rect.width > 0 && rect.height > 0;
      });
    })()`));
  }

  async function focusFollowupInput() {
    return Boolean(await evaluate(`(() => {
      const selectors = [
        'textarea[aria-label="Ask anything"]',
        'textarea[placeholder="Ask anything"]',
        'textarea[aria-label*="follow" i]',
        'textarea[placeholder*="follow" i]',
        '[contenteditable="true"][aria-label*="Ask anything" i]'
      ];
      const elements = selectors.flatMap((selector) =>
        Array.from(document.querySelectorAll(selector))
      );
      const target = elements.find((element) => {
        const rect = element.getBoundingClientRect();
        return rect.width > 0 && rect.height > 0;
      });
      if (!target) return false;
      target.focus();
      target.click();
      return true;
    })()`));
  }

  async function followupInputStillHasText() {
    return Boolean(await evaluate(`(() => {
      const selectors = [
        'textarea[aria-label="Ask anything"]',
        'textarea[placeholder="Ask anything"]',
        'textarea[aria-label*="follow" i]',
        'textarea[placeholder*="follow" i]',
        '[contenteditable="true"][aria-label*="Ask anything" i]'
      ];
      const elements = selectors.flatMap((selector) =>
        Array.from(document.querySelectorAll(selector))
      );
      const target = elements.find((element) => {
        const rect = element.getBoundingClientRect();
        return rect.width > 0 && rect.height > 0;
      });
      if (!target) return false;
      const value = target.value !== undefined
        ? target.value
        : (target.innerText || '');
      return String(value).trim().length > 0;
    })()`));
  }

  async function clickSendButton() {
    return Boolean(await evaluate(`(() => {
      const buttons = Array.from(document.querySelectorAll(
        'button, [role="button"]'
      ));
      const target = buttons.find((element) => {
        const aria = (element.getAttribute('aria-label') || '').trim().toLowerCase();
        const text = (element.innerText || element.textContent || '').trim().toLowerCase();
        const rect = element.getBoundingClientRect();
        return (
          rect.width > 0 && rect.height > 0 &&
          (aria === 'send' || text === 'send')
        );
      });
      if (!target) return false;
      target.click();
      return true;
    })()`));
  }

  async function submitFollowup(questionText) {
    if (!(await focusFollowupInput())) return false;
    step("Focused the current AI Mode follow-up input.");
    await send("Input.insertText", { text: questionText });
    await sleep(400);
    step("Typed the follow-up question into the AI Mode thread.");
    await send("Input.dispatchKeyEvent", {
      type: "keyDown",
      key: "Enter",
      code: "Enter",
      windowsVirtualKeyCode: 13,
      nativeVirtualKeyCode: 13,
    });
    await send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: "Enter",
      code: "Enter",
      windowsVirtualKeyCode: 13,
      nativeVirtualKeyCode: 13,
    });
    await sleep(900);
    if (await followupInputStillHasText()) {
      if (await clickSendButton()) {
        step("Clicked Send to submit the follow-up question.");
      }
    } else {
      step("Submitted the follow-up question.");
    }
    return true;
  }

  function commonPrefixLength(left, right) {
    const limit = Math.min(left.length, right.length);
    let index = 0;
    while (index < limit && left[index] === right[index]) index += 1;
    return index;
  }

  async function waitForFollowupAnswer(
    baselineText,
    questionText,
    timeoutMs = 45000
  ) {
    const started = Date.now();
    const baselineMarkers = (
      String(baselineText).match(/AI Mode response is ready/g) || []
    ).length;
    let lastNewText = "";
    let lastChange = 0;
    while (Date.now() - started < timeoutMs) {
      const snapshot = await pageSnapshot();
      if (snapshot.blocked) return { ...snapshot, kind: "blocked" };
      if (snapshot.unavailable) return { ...snapshot, kind: "unavailable" };
      const currentText = snapshot.text;
      const prefix = commonPrefixLength(String(baselineText), currentText);
      let newText = currentText.slice(prefix).trim();
      if (newText.length < 80) {
        const questionIndex = currentText.lastIndexOf(questionText);
        if (questionIndex >= 0) {
          newText = currentText.slice(questionIndex).trim();
        }
      }
      if (newText.length >= 80) {
        if (newText !== lastNewText) {
          lastNewText = newText;
          lastChange = Date.now();
        } else if (lastChange && Date.now() - lastChange >= 1500) {
          const currentMarkers = (
            currentText.match(/AI Mode response is ready/g) || []
          ).length;
          const complete =
            currentMarkers > baselineMarkers ||
            /AI Mode response is ready|AI can make mistakes|Would you like to/i.test(
              newText
            ) ||
            Date.now() - lastChange >= 2500;
          return {
            ...snapshot,
            kind: "stable",
            newText: lastNewText,
            complete,
          };
        }
      }
      await sleep(200);
    }
    return {
      ...(await pageSnapshot()),
      kind: "timeout",
      newText: lastNewText,
      complete: false,
    };
  }

  async function waitForAnswerStable(timeoutMs = 45000, stableMs = 700) {
    const started = Date.now();
    const doneMarkers = [
      /AI Mode response is ready/i,
      /AI can make mistakes/i,
      /AI responses may include mistakes/i,
      /Would you like to explore:/i,
      /Sponsored/i,
    ];
    let lastAnswer = "";
    let lastChange = 0;
    let expansions = 0;
    let lastExpandAt = 0;
    while (Date.now() - started < timeoutMs) {
      const snapshot = await pageSnapshot();
      if (snapshot.blocked) return { ...snapshot, kind: "blocked" };
      if (snapshot.unavailable) return { ...snapshot, kind: "unavailable" };
      const text = snapshot.text;

      if (
        expansions < 3 &&
        Date.now() - lastExpandAt > 1000 &&
        await expandShowMore()
      ) {
        expansions += 1;
        lastExpandAt = Date.now();
        step(`Expanded a Show more control (${expansions}/3) to reveal the full answer.`);
        lastAnswer = "";
        lastChange = 0;
        await sleep(400);
        continue;
      }

      const index = text.lastIndexOf(question);
      const afterQuestion = index >= 0
        ? text.slice(index + question.length)
        : text;
      const answer = afterQuestion
        .replace("[Highlight start]", "")
        .replace("[Highlight end]", "")
        .trim();
      const done = doneMarkers.some((marker) => marker.test(text));
      if (answer.length > 80 || text.length > 800) {
        if (answer !== lastAnswer) {
          lastAnswer = answer;
          lastChange = Date.now();
        } else if (lastChange) {
          const stableFor = Date.now() - lastChange;
          if (done && stableFor >= 300) {
            return { ...snapshot, kind: "stable", complete: true };
          }
          if (
            !done &&
            stableFor >= 3000 &&
            Date.now() - started > 4000
          ) {
            return { ...snapshot, kind: "stable", complete: false };
          }
        }
      }
      await sleep(200);
    }
    return { ...(await pageSnapshot()), kind: "timeout" };
  }

  const imageAnswerSlice = (text) => {
    const value = String(text || "");
    const match = value.match(/AI Mode reply for\s+\d+\s+images?/i);
    return match ? value.slice(match.index) : value;
  };

  async function waitForImageAttachment(timeoutMs = 15000) {
    const started = Date.now();
    while (Date.now() - started < timeoutMs) {
      const attached = await evaluate(`(() => {
        const inputs = Array.from(document.querySelectorAll('input[type=file]'));
        const plate = document.querySelector('[data-xid="aim-mars-input-plate"]');
        const plateText = plate ? (plate.innerText || '') : '';
        const hasFileName = /\.(?:png|jpe?g|webp|gif)/i.test(plateText);
        const hasPlateImage = Boolean(plate) && Array.from(
          plate.querySelectorAll('img')
        ).some((img) => {
          const src = String(img.currentSrc || img.src || '');
          return src.startsWith('data:image/');
        });
        if (hasFileName || hasPlateImage) return true;
        return inputs.some((el) => el.files && el.files.length > 0);
      })()`);
      if (attached) return true;
      await sleep(200);
    }
    return false;
  }

  async function uploadImageInput(filePath) {
    const opened = await evaluate(`(() => {
      const button = document.querySelector(
        'button[aria-label="Add files, tools, and select a model"]'
      );
      if (!button) return false;
      button.click();
      return true;
    })()`);
    if (!opened) {
      step("Could not find the AI Mode attachment menu.");
      return false;
    }
    await sleep(700);
    const choseImages = await evaluate(`(() => {
      const item = Array.from(document.querySelectorAll(
        '[role="menuitem"], button'
      )).find((el) =>
        (el.getAttribute('aria-label') || '').trim().toLowerCase() ===
        'add images'
      );
      if (!item) return false;
      item.click();
      return true;
    })()`);
    if (!choseImages) {
      step("Could not find the Add images menu item.");
      return false;
    }
    await sleep(700);
    try {
      const documentTree = await send("DOM.getDocument", { depth: -1 });
      let node = await send("DOM.querySelector", {
        nodeId: documentTree.root.nodeId,
        selector: 'input[type=file][accept*="image"]',
      });
      if (!node?.nodeId) {
        node = await send("DOM.querySelector", {
          nodeId: documentTree.root.nodeId,
          selector: "input[type=file]",
        });
      }
      if (!node?.nodeId) {
        step("Could not find the AI Mode image file input.");
        return false;
      }
      await send("DOM.setFileInputFiles", {
        files: [filePath],
        nodeId: node.nodeId,
      });
    } catch (error) {
      step(`Could not attach the image: ${error?.message || error}`);
      return false;
    }
    const attached = await waitForImageAttachment();
    if (!attached) step("The image was set but no preview became visible.");
    return attached;
  }

  async function submitImagePrompt(questionText = "") {
    const focused = await evaluate(`(() => {
      const target = Array.from(document.querySelectorAll(
        'textarea[aria-label="Ask anything"]'
      )).find((element) => {
        const rect = element.getBoundingClientRect();
        return rect.width > 0 && rect.height > 0;
      });
      if (!target) return false;
      target.focus();
      target.click();
      return true;
    })()`);
    if (!focused) return false;
    await sleep(500);
    if (questionText) {
      await send("Input.insertText", { text: questionText });
      await sleep(300);
      step("Typed the image question into the AI Mode textbox.");
    }
    await send("Input.dispatchKeyEvent", {
      type: "keyDown",
      key: "Enter",
      code: "Enter",
      windowsVirtualKeyCode: 13,
      nativeVirtualKeyCode: 13,
    });
    await send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: "Enter",
      code: "Enter",
      windowsVirtualKeyCode: 13,
      nativeVirtualKeyCode: 13,
    });
    await sleep(900);
    const stillPending = await evaluate(`(() => {
      const body = document.body.innerText || '';
      if (/You sent:\s*\d+\s+images?/i.test(body)) return false;
      const plate = document.querySelector('[data-xid="aim-mars-input-plate"]');
      return Boolean(
        plate && /\.(?:png|jpe?g|webp|gif)/i.test(plate.innerText || '')
      );
    })()`);
    if (stillPending && (await clickSendButton())) {
      step("Clicked Send to submit the image prompt.");
      await sleep(500);
    }
    return true;
  }

  async function waitForImageAnswer(timeoutMs = 60000, stableMs = 1200) {
    const started = Date.now();
    let lastText = "";
    let lastChange = 0;
    while (Date.now() - started < timeoutMs) {
      const snapshot = await pageSnapshot();
      if (snapshot.blocked) return { ...snapshot, kind: "blocked" };
      if (snapshot.unavailable) return { ...snapshot, kind: "unavailable" };
      const fullText = String(snapshot.text || "");
      if (/AI Mode reply for\s+\d+\s+images?/i.test(fullText)) {
        const text = imageAnswerSlice(fullText);
        if (text.length >= 40) {
          if (text !== lastText) {
            lastText = text;
            lastChange = Date.now();
          } else if (lastChange && Date.now() - lastChange >= stableMs) {
            const complete = /AI Mode response is ready/i.test(fullText);
            if (complete || Date.now() - lastChange >= 8000) {
              return {
                ...snapshot,
                kind: "stable",
                text,
                complete,
                image_mode: true,
              };
            }
          }
        }
      }
      await sleep(200);
    }
    return {
      ...(await pageSnapshot()),
      kind: "timeout",
      text: lastText,
      complete: false,
      image_mode: true,
    };
  }

  const directUrl = (host, suffix = "") =>
    imageMode
      ? `https://${host}/search?udm=50${suffix}`
      : `https://${host}/search?udm=50&q=${encodedPrompt}${suffix}`;

  const attempts = [
    {
      id: "direct",
      label: "direct www.google.com URL",
      run: async () => directUrl("www.google.com", "&hl=en&gl=us"),
    },
    {
      id: "ncr",
      label: "google.com/ncr primer, then direct URL",
      run: async () => {
        step("Opening https://www.google.com/ncr as a primer.");
        await navigateAndWait("https://www.google.com/ncr", 3000);
        await dismissConsent();
        return directUrl("www.google.com", "&hl=en&gl=us");
      },
    },
    {
      id: "home",
      label: "home-page primer, then direct URL",
      run: async () => {
        step("Opening https://www.google.com/ as a primer.");
        await navigateAndWait("https://www.google.com/", 3000);
        await dismissConsent();
        return directUrl("www.google.com", "&hl=en&gl=us");
      },
    },
    {
      id: "uk",
      label: "UK Google domain",
      run: async () => directUrl("www.google.co.uk", "&hl=en&gl=uk"),
    },
    {
      id: "ca",
      label: "Canadian Google domain",
      run: async () => directUrl("www.google.ca", "&hl=en&gl=ca"),
    },
    {
      id: "au",
      label: "Australian Google domain",
      run: async () => directUrl("www.google.com.au", "&hl=en&gl=au"),
    },
  ];

  const savedState = readChromeState() || {};
  const warmRoute = String(savedState.last_success_route || "");
  const warmAt = Number(savedState.last_success_at) || 0;
  if (warmRoute && Date.now() - warmAt < 30 * 60 * 1000) {
    const warmIndex = attempts.findIndex((item) => item.id === warmRoute);
    if (warmIndex > 0) {
      const [warmAttempt] = attempts.splice(warmIndex, 1);
      attempts.unshift(warmAttempt);
      step(`Starting with the last successful route: ${warmAttempt.label}.`);
    }
  }

  let lastReason = "";
  let openedUrl = "";
  let openedTitle = "";
  let openedRoute = "";
  let blockedRoutes = 0;
  let unavailableRoutes = 0;

  for (let index = 0; index < attempts.length; index += 1) {
    const attempt = attempts[index];
    let targetUrl = "";
    try {
      targetUrl = await attempt.run();
    } catch (error) {
      step(
        `Attempt ${index + 1} (${attempt.label}) failed while preparing: ` +
        `${error?.message || error}.`
      );
      lastReason = `Attempt ${index + 1} failed while preparing the page.`;
      continue;
    }
    step(`Attempt ${index + 1} (${attempt.label}): opening ${targetUrl}`);
    await navigateAndWait(targetUrl, 5000);
    await dismissConsent();
    const outcome = await waitForAttemptOutcome(5000);
    const pageUrl = outcome.pageUrl;
    const title = outcome.title;
    step(`Attempt ${index + 1} current URL: ${pageUrl}`);

    if (outcome.kind === "blocked") {
      blockedRoutes += 1;
      step(`Attempt ${index + 1} hit Google's robot/unusual-traffic page.`);
      lastReason =
        "AI Mode is not available because Google returned a robot/unusual-traffic page on every attempted route.";
      continue;
    }
    if (outcome.kind === "unavailable") {
      unavailableRoutes += 1;
      step(`Attempt ${index + 1} reports AI Mode is not available here.`);
      lastReason =
        "AI Mode is not available: Google reports it is not currently available on this device or account.";
      continue;
    }
    if (outcome.kind !== "ai_mode") {
      step(`Attempt ${index + 1} did not render an AI Mode answer.`);
      lastReason =
        "AI Mode is not available because the direct AI Mode URL did not show an AI Mode answer.";
      continue;
    }

    step(`Attempt ${index + 1} rendered an AI Mode page; using it.`);
    openedUrl = pageUrl;
    openedTitle = title;
    openedRoute = attempt.id;
    updateChromeState({
      last_success_route: openedRoute,
      last_success_at: Date.now(),
      ai_thread: {
        active: true,
        last_activity: Date.now(),
        thread_url: openedUrl,
        question: imageMode
          ? `image search: ${path.basename(imagePath)}`
          : question,
      },
    });
    break;
  }

  if (!openedUrl) {
    updateChromeState({
      ai_thread: { active: false, last_activity: Date.now() },
    });
    let screenshot = "";
    if (captureScreenshotEnabled) {
      step("All direct AI Mode routes failed; capturing the last page for inspection.");
      screenshot = await captureScreenshot();
      step(screenshot ? "Captured the failure screenshot." : "Could not capture a screenshot.");
    } else {
      step("All direct AI Mode routes failed; screenshot capture is disabled.");
    }
    ws.close();
    finish({
      ok: true,
      ai_mode_available: false,
      blocked: blockedRoutes === attempts.length,
      reason:
        lastReason ||
        "AI Mode is not available.",
      screenshot,
    });
    return;
  }

  if (imageMode) {
    step("Opening the AI Mode attachment menu.");
    const uploaded = await uploadImageInput(imagePath);
    if (!uploaded) {
      ws.close();
      finish({
        ok: false,
        error: "Could not upload the image into Google AI Mode.",
      });
      return;
    }
    step("Added the image to the AI Mode prompt.");
    if (!(await submitImagePrompt(question))) {
      ws.close();
      finish({
        ok: false,
        error: "Could not focus or submit the Google AI Mode image prompt.",
      });
      return;
    }
    step("Pressed Enter in the AI Mode textbox.");
  }

  step(
    imageMode
      ? "Waiting for the AI Mode image answer to finish streaming."
      : "Waiting for the AI Mode answer to finish streaming."
  );
  const answerWait = imageMode
    ? await waitForImageAnswer()
    : await waitForAnswerStable();
  if (answerWait.kind !== "stable") {
    let reason = "AI Mode did not return a stable answer.";
    if (answerWait.kind === "blocked") {
      reason =
        "AI Mode is not available because Google returned a robot/unusual-traffic page.";
    } else if (answerWait.kind === "unavailable") {
      reason =
        "AI Mode is not available: Google reports it is not currently available on this device or account.";
    }
    step(reason);
    let screenshot = "";
    if (captureScreenshotEnabled) {
      screenshot = await captureScreenshot();
      step(screenshot ? "Captured the failure screenshot." : "Could not capture a screenshot.");
    }
    ws.close();
    finish({
      ok: true,
      ai_mode_available: false,
      blocked: answerWait.kind === "blocked",
      reason,
      screenshot,
    });
    return;
  }
  step(
    answerWait.complete
      ? "Detected the AI Mode completion marker; the full answer is ready."
      : "Answer stabilized without a completion marker; using the stability fallback."
  );
  step("The AI Mode answer text stabilized.");

  step("Extracting code blocks from the AI Mode answer.");
  const codeData = await extractCodeBlocks(
    imageMode ? String(answerWait.text || "") : null
  );
  const answerText = String(codeData?.answer || answerWait.text || "");
  const codeBlocks = Array.isArray(codeData?.blocks) ? codeData.blocks : [];
  step(`Captured ${answerText.length} characters with ${codeBlocks.length} code block(s).`);

  step("Extracting source/reference links from the AI Mode page.");
  const sources = await extractSourceLinks();
  step(`Found ${Array.isArray(sources) ? sources.length : 0} source link(s).`);

  let carouselImages = [];
  if (wantsImages) {
    step("Capturing image carousel images from the AI Mode page.");
    carouselImages = await extractCarouselImages();
    step(`Captured ${carouselImages.length} carousel image(s).`);
  }

  let screenshot = "";
  if (captureScreenshotEnabled) {
    step("Capturing a screenshot of the AI Mode answer.");
    screenshot = await captureScreenshot();
    step(screenshot ? "Captured the AI Mode screenshot." : "Could not capture a screenshot.");
  } else {
    step("Skipped screenshot capture (set GOOGLE_AI_SCREENSHOT=1 to enable).");
  }
  ws.close();
  finish({
    ok: true,
    ai_mode_available: true,
    blocked: false,
    prompt_entered: true,
    page_url: openedUrl,
    title: openedTitle,
    route: openedRoute,
    followup: false,
    image_mode: imageMode,
    screenshot,
    answer_text: answerText,
    answer_complete: Boolean(answerWait.complete),
    code_blocks: Array.isArray(codeBlocks) ? codeBlocks : [],
    sources: Array.isArray(sources) ? sources : [],
    carousel_images: carouselImages,
  });
}

main().catch((error) => {
  finish({ ok: false, error: error?.message || String(error) });
});

watchdogId = setTimeout(() => {
  finish({ ok: false, error: "Headless Chrome timed out" });
}, 70000);
