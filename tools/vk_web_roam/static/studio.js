"use strict";

const $ = id => document.getElementById(id);
const setPressed = (el, value) => el.setAttribute("aria-pressed", String(value));
const clamp = (x, min, max) => Math.min(max, Math.max(min, x));
const tau = 2 * Math.PI;
const degrees = 360 / tau;
const wrap = x => Math.atan2(Math.sin(x), Math.cos(x));
const copy = obj => JSON.parse(JSON.stringify(obj));
const titles = {
  hybrid: "Hybrid", u8_raw: "U8 原图", restir: "ReSTIR DI", pathtrace: "Path Trace",
  debug_normal: "法线", debug_albedo: "反照率"
};
const passes = [
  ["u8_solve_ms", "U8 GI", "#79e4c8"], ["gbuffer_flight_ms", "Flight", "#76bdff"],
  ["restir_ms", "ReSTIR", "#c4a1ff"], ["actor_ms", "Actor", "#ffb876"],
  ["denoiser_ms", "降噪", "#e7e99c"], ["present_ms", "输出", "#eb8e9e"],
  ["pt_ms", "PT", "#f6d876"]
].map(([key, title, color]) => {
  const item = document.createElement("div");
  item.className = "pass";
  item.textContent = title;
  item.style.setProperty("--color", color);
  const ms = document.createElement("b");
  item.append(ms);
  $("passes").append(item);
  const part = document.createElement("div");
  part.style.background = color;
  $("bar").append(part);
  return {key, ms, part, item};
});

const sliders = {
  fov: v => Math.round(v) + "°",
  exposure: v => (v > 0 ? "+" : "") + v.toFixed(1) + " EV",
  light_scale: v => v.toFixed(2) + "×",
  key: v => v.toFixed(1),
  height: v => v.toFixed(2) + " m",
  actor_yaw: v => Math.round(v) + "°",
  actor_phase: v => Math.round(v) + "°"
};
const held = new Set();
const recorder = $("image").getContext("2d", {alpha: false});
const historyMs = [];
const headerDelays = [];
let transferMs = 0;
let config, state, socket, current, header, nextSeq = 1, shown = 0, decoding = 0;
let cut = true, paused = false, dirty = true, generation = 0, selected = "actor", walking = false;
let view = 0, walkTime = 0, lastUpdate = 0, frameCount = 0, startTime = 0;
let snapshotSeq = 0, noticeTimer;
let shownGeneration = 0, frozenThrough = 0;

function status(title, info = "", failed = false) {
  $("overlay").hidden = !title;
  $("message").textContent = title;
  $("detail").textContent = info;
  document.querySelector(".loader").hidden = failed;
  $("retry").hidden = !failed;
  $("live").classList.toggle("on", !title && !paused);
  $("live").textContent = failed ? "离线" : title ? "连接中" : paused ? "暂停" : "LIVE";
}

function transmit() {
  // Bound outstanding work to two frames, including any binary body on
  // the wire. Tell the server which RGB frame still needs to be retained.
  const receiving = Number(header?.type === "frame");
  if (!state || !socket || socket.readyState !== WebSocket.OPEN ||
      current || decoding + receiving >= 2 || (paused && !dirty) || document.hidden) return;
  if (receiving) {
    const packet = header;
    const wait = packet.nextAt - performance.now();
    if (wait > 1) {
      if (!packet.timer) packet.timer = setTimeout(() => {
        packet.timer = null;
        if (packet === header) transmit();
      }, wait);
      return;
    }
  }
  const seq = nextSeq++;
  const {mode_left, mode_right, split, split_x} = state;
  current = {seq, gen: generation, begin: performance.now(), mode_left, mode_right, split, split_x, eye: state.eye};
  socket.send(JSON.stringify({type: "frame", seq, visible: shown, state: {...state, reset: cut}}));
  dirty = cut = false;
}

function change(reset = false) {
  dirty = true;
  cut ||= reset;
  transmit();
}

function stats(meta, request, now) {
  if (!startTime) startTime = now;
  else ++frameCount;
  historyMs.push(meta.total_ms);
  if (historyMs.length > 120) historyMs.shift();
  if (now - startTime >= 500) {
    $("fps").textContent = (1000 * frameCount / (now - startTime)).toFixed(1);
    startTime = now;
    frameCount = 0;
  }
  if (now - lastUpdate < 90 && !paused && !meta.reset) return;
  lastUpdate = now;
  $("ms").textContent = meta.total_ms.toFixed(2);
  $("jpegTime").textContent = meta.jpeg_ms.toFixed(1);
  $("rtt").textContent = Math.round(now - request.begin);
  for (const {key, item, part, ms} of passes) {
    const value = meta[key];
    part.hidden = item.hidden = !value;
    part.style.flex = value + " 0 0";
    ms.textContent = value.toFixed(2);
  }
  const graph = $("graph");
  const c = graph.getContext("2d");
  const max = Math.max(16.67, ...historyMs);
  c.clearRect(0, 0, graph.width, graph.height);
  c.beginPath();
  historyMs.forEach((v, i) => c.lineTo((120 - historyMs.length + i) * graph.width / 120,
                                       graph.height - v * (graph.height - 4) / max));
  c.strokeStyle = "#79e4c8";
  c.lineWidth = 2;
  c.stroke();
}

function display(meta, request, bitmap) {
  if (request.seq <= Math.max(shown, frozenThrough) || request.gen !== generation) return;
  shown = request.seq;
  shownGeneration = request.gen;
  $("snapshot").disabled = snapshotSeq !== 0;
  const image = $("image");
  if (image.width !== meta.width || image.height !== meta.height) {
    image.width = meta.width;
    image.height = meta.height;
  }
  recorder.drawImage(bitmap, 0, 0);
  image.dataset.frame = meta.frame;
  const {mode_left: a, mode_right: b, split, split_x: x} = request;
  // Controls can already target the next frame. Anchor the overlay to the
  // same camera and split as the pixels, even if playback pauses mid-drag.
  $("position").textContent = "XYZ  " + request.eye.map(v => v.toFixed(2)).join("  ");
  $("divider").hidden = !split;
  $("divider").style.left = x * 100 + "%";
  $("divider").setAttribute("aria-valuenow", Math.round(x * 100));
  $("leftTitle").textContent = titles[a].toUpperCase();
  $("rightTitle").textContent = titles[b].toUpperCase();
  $("badgeA").hidden = split && x < .12;
  $("badgeB").hidden = !split || x > .88;
  $("ptNote").hidden = !meta.pt_spp && !meta.restir_ms ||
    !meta.pt_spp && a !== "restir" && !(split && b === "restir");
  $("spp").textContent = meta.pt_spp ? meta.pt_spp + " SPP" : "ReSTIR DI";
  if (!$("overlay").hidden) status("");
  stats(meta, request, performance.now());
}

function connect() {
  if (socket) socket.close();
  current = header = null;
  // A new socket starts a fresh renderer. Keep the chosen controls but
  // never carry frame counters, paused cutoffs or timings across sessions.
  nextSeq = 1;
  shown = snapshotSeq = frozenThrough = 0;
  frameCount = startTime = lastUpdate = 0;
  $("fps").textContent = "–";
  historyMs.length = 0;
  headerDelays.length = 0;
  transferMs = 0;
  $("snapshot").disabled = true;
  generation++;
  status("正在连接渲染器");
  const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
  socket = ws;
  ws.binaryType = "arraybuffer";
  let reason = "";
  ws.onclose = () => {
    if (socket !== ws) return;
    held.clear();
    $("snapshot").disabled = true;
    status("连接已断开", reason || "请确认本地服务和 SSH 转发正常，并关闭其他控制页面。", true);
  };
  ws.onmessage = event => {
    if (ws !== socket) return;
    if (typeof event.data === "string") {
      const msg = JSON.parse(event.data);
      if (msg.type === "hello") {
        config = msg;
        if (!state) state = copy(msg.state);
        $("device").textContent = "GPU " + msg.device;
        for (const id of ["mode_left", "mode_right", "resolution"]) {
          const values = id === "resolution" ? msg.sizes : msg.modes;
          $(id).replaceChildren(...values.map(v => new Option(titles[v] || v.replace("x", " × "), v)));
        }
        refresh();
        change(true);
      } else if (msg.type === "status") {
        const preparing = msg.stage === "prepare";
        status(preparing ? "正在构建场景缓存" : "正在加载场景",
               preparing ? "首次构建需要几分钟，缓存可供下次使用。" : "正在准备光照、加速结构和着色器。");
      } else if (msg.type === "error") {
        reason = msg.detail;
        ws.close();
      } else if (msg.type === "expired") {
        if (msg.seq === snapshotSeq) finishSnapshot("该帧已过期，请暂停后重新保存");
      } else if (msg.type === "frame") {
        if (!current || current.seq !== msg.seq || header) {
          reason = "渲染帧序号异常。";
          ws.close();
          return;
        }
        // Overlap the next request with this JPEG transfer. On slow links
        // send it near the end of the transfer to avoid queuing old poses.
        const received = performance.now();
        headerDelays.push(received - current.begin);
        if (headerDelays.length > 6) headerDelays.shift();
        const nextAt = received + transferMs - Math.min(...headerDelays);
        header = {...msg, request: current, received, nextAt};
        current = null;
        transmit();
      } else if (msg.type === "snapshot") header = msg;
      return;
    }
    const meta = header;
    const req = meta?.request;
    if (meta && meta.type === "snapshot") {
      header = null;
      if (meta.seq !== snapshotSeq || meta.png_bytes !== event.data.byteLength) {
        finishSnapshot("快照不完整，请重新保存");
        return;
      }
      const blob = new Blob([event.data], {type: "image/png"});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "pluma-" + meta.scene + "-" + meta.seq + ".png";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
      finishSnapshot("已生成无损 PNG · " + meta.width + " × " + meta.height);
      return;
    }
    if (!req || !meta || req.seq !== meta.seq || meta.jpeg_bytes !== event.data.byteLength ||
        meta.invalid_pixels || meta.invalid_paths) {
      reason = "收到无效画面，请检查渲染器日志。";
      ws.close();
      return;
    }
    clearTimeout(meta.timer);
    const bodyMs = performance.now() - meta.received;
    transferMs = transferMs ? .7 * transferMs + .3 * bodyMs : bodyMs;
    header = null;
    // Decoding owns this slot until the bitmap is displayed or discarded.
    decoding++;
    transmit();
    createImageBitmap(new Blob([event.data], {type: "image/jpeg"})).then(bitmap => {
      if (socket === ws && ws.readyState === WebSocket.OPEN) display(meta, req, bitmap);
      bitmap.close();
    }).catch(() => {
      reason = "浏览器无法解码 JPEG。";
      ws.close();
    }).finally(() => {
      decoding--;
      transmit();
    });
  };
}

function syncSlider(id) {
  let value = id === "height" ? state.light[1] : state[id];
  if (id === "actor_yaw" || id === "actor_phase") value *= degrees;
  const input = $(id);
  input.value = value;
  input.style.setProperty("--progress", (value - input.min) / (input.max - input.min) * 100 + "%");
  input.nextElementSibling.value = sliders[id](value);
}

function syncView(index) {
  view = index;
  for (const btn of document.querySelectorAll("[data-view]")) setPressed(btn, Number(btn.dataset.view) === index);
}

function syncSplit() {
  setPressed($("split"), state.split);
  $("mode_right").parentElement.classList.toggle("active", state.split);
}

function refresh() {
  for (const btn of document.querySelectorAll("[data-scene]")) setPressed(btn, btn.dataset.scene === state.scene);
  for (const btn of $("rounds").children) setPressed(btn, Number(btn.textContent) === state.k_rounds);
  for (const id of ["resolution", "mode_left", "mode_right"]) $(id).value = state[id];
  for (const id of ["actor", "use_restir"]) $(id).checked = state[id];
  for (const id of Object.keys(sliders)) syncSlider(id);
  $("walk").checked = walking;
  syncView(view);
  syncSplit();
  drawPad();
}

function selectView(index) {
  if (!state) return;
  Object.assign(state, copy(config.scenes[state.scene].views[index]));
  syncView(index);
  syncSlider("fov");
  drawPad();
  change(true);
}

function loadScene(name, resetAll = false) {
  if (!state || (name === state.scene && !resetAll)) return;
  const {resolution, mode_left, mode_right, split, split_x, use_restir, k_rounds} = state;
  state = copy(config.defaults[name]);
  if (!resetAll) Object.assign(state, {resolution, mode_left, mode_right, split, split_x, use_restir, k_rounds});
  view = 0;
  walking = false;
  selected = "actor";
  generation++;
  startTime = frameCount = 0;
  historyMs.length = 0;
  refresh();
  change(true);
}

for (const btn of document.querySelectorAll("[data-scene]")) btn.onclick = () => loadScene(btn.dataset.scene);
for (const btn of document.querySelectorAll("[data-view]")) btn.onclick = () => selectView(Number(btn.dataset.view));
$("reset").onclick = () => state && loadScene(state.scene, true);
for (let i = 1; i <= 6; i++) {
  const btn = document.createElement("button");
  btn.textContent = i;
  btn.onclick = () => {
    if (!state) return;
    state.k_rounds = i;
    refresh();
    change();
  };
  $("rounds").append(btn);
}

for (const id of Object.keys(sliders)) {
  $(id).oninput = event => {
    if (!state) return;
    const value = event.target.valueAsNumber;
    if (id === "height") state.light[1] = value;
    else if (id === "actor_yaw" || id === "actor_phase") {
      walking = $("walk").checked = false;
      state[id] = value / degrees;
    } else state[id] = value;
    if (id === "fov") syncView(-1);
    syncSlider(id);
    drawPad();
    change();
  };
}

for (const id of ["mode_left", "mode_right", "resolution"]) {
  $(id).onchange = event => {
    if (!state) return;
    state[id] = event.target.value;
    if (id === "mode_right") state.split = true;
    if (id === "resolution") {
      generation++;
      frameCount = startTime = 0;
    }
    syncSplit();
    change(id === "resolution");
    event.target.blur();
  };
}
$("split").onclick = () => {
  if (!state) return;
  state.split = !state.split;
  syncSplit();
  change();
};
$("use_restir").onchange = () => {
  if (!state) return;
  state.use_restir = $("use_restir").checked;
  change();
};

function drag(el, onStart, onMove) {
  let pointer = null;
  el.onpointerdown = event => {
    if (!state || event.button !== 0 || pointer !== null) return;
    pointer = event.pointerId;
    el.setPointerCapture(pointer);
    onStart(event);
  };
  el.onpointermove = event => {
    if (event.pointerId === pointer) onMove(event);
  };
  el.onlostpointercapture = () => { pointer = null; };
}

function wipe(event) {
  const area = $("image").getBoundingClientRect();
  state.split_x = clamp((event.clientX - area.left) / area.width, 0, 1);
  change();
}
drag($("divider"), wipe, wipe);
$("divider").onkeydown = event => {
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
  event.preventDefault();
  state.split_x = clamp(state.split_x + (event.key === "ArrowLeft" ? -.02 : .02), 0, 1);
  change();
};

let lastX, lastY;
drag($("image"), e => {
  $("stage").focus({preventScroll: true});
  lastX = e.clientX;
  lastY = e.clientY;
}, e => {
  const sensitivity = state.fov / degrees / $("image").clientWidth;
  state.yaw = wrap(state.yaw + (e.clientX - lastX) * sensitivity);
  state.pitch = clamp(state.pitch - (e.clientY - lastY) * sensitivity, -1.55, 1.55);
  lastX = e.clientX;
  lastY = e.clientY;
  syncView(-1);
  drawPad();
  change();
});
$("image").onwheel = event => {
  if (!state) return;
  event.preventDefault();
  state.fov = clamp(state.fov + Math.sign(event.deltaY) * 2, 25, 120);
  syncView(-1);
  syncSlider("fov");
  drawPad();
  change();
};

// Coordinates on the pad span each room's XZ limits. Project the camera
// frustum through the same transform, including non-square room bounds.
function padAxes() {
  const [x0, x1, z0, z1] = config.scenes[state.scene].bounds;
  const w = $("pad").clientWidth, h = $("pad").clientHeight;
  const sx = (w - 26) / (x1 - x0), sz = (h - 26) / (z1 - z0);
  return {
    w, h,
    map: (x, z) => [13 + (x - x0) * sx, 13 + (z - z0) * sz],
    invert: (u, v) => [clamp(x0 + (u - 13) / sx, x0, x1), clamp(z0 + (v - 13) / sz, z0, z1)]
  };
}

function drawPad() {
  if (!state) return;
  const pad = $("pad");
  const {w, h, map} = padAxes();
  if (pad.width !== 2 * w || pad.height !== 2 * h) {
    pad.width = 2 * w;
    pad.height = 2 * h;
  }
  const c = pad.getContext("2d");
  c.setTransform(2, 0, 0, 2, 0, 0);
  c.clearRect(0, 0, w, h);
  c.strokeStyle = "#242d33";
  c.lineWidth = 1;
  c.beginPath();
  for (let i = 0; i <= 10; ++i) {
    const x = 13 + (w - 26) * i / 10;
    c.moveTo(x, 13); c.lineTo(x, h - 13);
    if (i > 5) continue;
    const z = 13 + (h - 26) * i / 5;
    c.moveTo(13, z); c.lineTo(w - 13, z);
  }
  c.stroke();
  c.strokeStyle = "#414d54";
  c.strokeRect(13, 13, w - 26, h - 26);
  const [x, , z] = state.eye;
  const [u, v] = map(x, z);
  c.beginPath();
  c.moveTo(u, v);
  for (let i = -12; i <= 12; ++i) {
    const a = state.yaw + i / 24 * state.fov / degrees;
    c.lineTo(...map(x + 1.55 * Math.sin(a), z - 1.55 * Math.cos(a)));
  }
  c.closePath();
  c.fillStyle = "#97b4ce2a";
  c.fill();
  c.fillStyle = "#d9e7f1";
  c.beginPath();
  c.arc(u, v, 3.7, 0, tau);
  c.fill();
  function point(kind, color, on, a, b) {
    const [px, py] = map(a, b);
    c.strokeStyle = c.fillStyle = color;
    c.beginPath();
    c.arc(px, py, 5.5, 0, tau);
    if (on) c.fill();
    else c.stroke();
    if (kind === selected) {
      c.beginPath();
      c.arc(px, py, 10, 0, tau);
      c.stroke();
      $("padCoords").textContent = "X " + a.toFixed(2) + "  Z " + b.toFixed(2);
    }
  }
  point("lamp", "#ffc179", state.key > 0, state.light[0], state.light[2]);
  point("actor", "#7aedd0", state.actor, state.actor_x, state.actor_z);
  setPressed($("moveActor"), selected === "actor");
  setPressed($("moveLamp"), selected === "lamp");
}

function dragPoint(event) {
  const rect = $("pad").getBoundingClientRect();
  const [x, z] = padAxes().invert(event.clientX - rect.left, event.clientY - rect.top);
  if (selected === "actor") {
    state.actor = $("actor").checked = true;
    walking = $("walk").checked = false;
    state.actor_x = x;
    state.actor_z = z;
  } else {
    if (state.key === 0) state.key = 2;
    state.light[0] = x;
    state.light[2] = z;
    syncSlider("key");
  }
  drawPad();
  change();
}
drag($("pad"), event => {
  const rect = $("pad").getBoundingClientRect();
  const {map} = padAxes();
  const distance = ([u, v]) => Math.hypot(event.clientX - rect.left - u, event.clientY - rect.top - v);
  const actor = distance(map(state.actor_x, state.actor_z));
  const lamp = distance(map(state.light[0], state.light[2]));
  if (Math.min(actor, lamp) < 13 && Math.abs(actor - lamp) > 1) selected = actor < lamp ? "actor" : "lamp";
  dragPoint(event);
}, dragPoint);
$("moveActor").onclick = () => { selected = "actor"; drawPad(); };
$("moveLamp").onclick = () => { selected = "lamp"; drawPad(); };
$("actor").onchange = () => {
  if (!state) return;
  state.actor = $("actor").checked;
  if (!state.actor) walking = $("walk").checked = false;
  drawPad();
  change();
};
$("walk").onchange = () => {
  if (!state) return;
  walking = $("walk").checked;
  if (walking) {
    selected = "actor";
    state.actor = $("actor").checked = true;
    walkTime = 0;
  }
  drawPad();
  change();
};
window.addEventListener("resize", drawPad);

$("pause").onclick = () => {
  if (!state) return;
  paused = !paused;
  if (paused && shown && shownGeneration === generation) {
    // Older packets may still be on the wire. Keep the exact visible frame
    // until a control is intentionally edited or playback resumes.
    frozenThrough = nextSeq - 1;
    dirty = false;
    held.clear();
    $("fps").textContent = "–";
  }
  $("paused").hidden = !paused;
  setPressed($("pause"), paused);
  $("pause").querySelector("use").setAttribute("href", paused ? "#i-play" : "#i-pause");
  startTime = frameCount = 0;
  if (!$("overlay").hidden) return;
  status("");
  if (!paused) transmit();
};
$("hudButton").onclick = () => {
  $("hud").hidden = !$("hud").hidden;
  setPressed($("hudButton"), !$("hud").hidden);
};
$("fullscreen").onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else if ($("stage").requestFullscreen) $("stage").requestFullscreen();
};
function finishSnapshot(message) {
  snapshotSeq = 0;
  $("snapshot").disabled = false;
  $("notice").textContent = message;
  $("notice").hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { $("notice").hidden = true; }, 1600);
}

$("snapshot").onclick = () => {
  if (!shown || snapshotSeq || socket.readyState !== WebSocket.OPEN || !$("overlay").hidden) return;
  snapshotSeq = shown;
  $("snapshot").disabled = true;
  socket.send(JSON.stringify({type: "snapshot", seq: snapshotSeq}));
};
$("help").onclick = () => $("guide").showModal();
$("closeGuide").onclick = () => $("guide").close();
$("retry").onclick = connect;

const shortcuts = {Space: "pause", KeyH: "hudButton", KeyF: "fullscreen", KeyP: "snapshot", Tab: "split"};
const flightKeys = ["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE", "KeyZ", "KeyC", "ShiftLeft", "ShiftRight"];
window.addEventListener("keydown", e => {
  if (!state || $("guide").open || e.ctrlKey || e.altKey || e.metaKey) return;
  if (e.target.matches("select, textarea, [contenteditable], input:not([type=range]):not([type=checkbox])")) return;
  if (e.code === "Space" && e.target.matches("input")) return;
  if (e.code === "Tab" && (e.shiftKey || ![document.body, $("stage")].includes(e.target))) return;
  if (flightKeys.includes(e.code)) {
    if (!$("overlay").hidden) return;
    e.preventDefault();
    held.add(e.code);
  } else if (shortcuts[e.code]) {
    e.preventDefault();
    if (!e.repeat) $(shortcuts[e.code]).click();
  } else if (!e.repeat && e.code === "KeyR") selectView(0);
  else if (!e.repeat && /^Digit[123]$/.test(e.code)) selectView(Number(e.code.slice(-1)) - 1);
});
window.addEventListener("keyup", e => held.delete(e.code));
window.addEventListener("blur", () => held.clear());
document.addEventListener("visibilitychange", () => {
  held.clear();
  startTime = frameCount = 0;
  if (!document.hidden) transmit();
});

let previousTime = performance.now();
function tick(now) {
  const dt = clamp((now - previousTime) / 1000, 0, .06);
  previousTime = now;
  requestAnimationFrame(tick);
  if (!state || paused || document.hidden || !$("overlay").hidden || $("guide").open) return;
  const axis = (plus, minus) => Number(held.has("Key" + plus)) - Number(held.has("Key" + minus));
  const forward = axis("W", "S"), right = axis("D", "A"), up = axis("E", "Q"), roll = axis("C", "Z");
  if (forward || right || up || roll) {
    const speed = held.has("ShiftLeft") || held.has("ShiftRight") ? 3.6 : 1.15;
    const d = dt * speed / Math.max(1, Math.hypot(forward, right, up));
    const horizontal = forward * Math.cos(state.pitch);
    const delta = [horizontal * Math.sin(state.yaw) + right * Math.cos(state.yaw),
                   forward * Math.sin(state.pitch) + up,
                   -horizontal * Math.cos(state.yaw) + right * Math.sin(state.yaw)];
    state.eye = state.eye.map((x, i) => clamp(x + d * delta[i], -50, 50));
    state.roll = wrap(state.roll + roll * dt * 1.1);
    syncView(-1);
    drawPad();
    change();
  }
  if (walking) {
    const scene = config.scenes[state.scene];
    walkTime += dt;
    const t = .7 * walkTime;
    state.actor_x = scene.travel * Math.sin(t);
    state.actor_z = scene.actor[1];
    state.actor_yaw = Math.cos(t) < 0 ? Math.PI : 0;
    state.actor_phase = (walkTime * 5.5) % tau;
    syncSlider("actor_yaw");
    syncSlider("actor_phase");
    drawPad();
    change();
  }
}

requestAnimationFrame(tick);
connect();
