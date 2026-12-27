// Appended to a temporary copy of the viewer by browser_replay.py only.
(async () => {
  const send = socket.send.bind(socket);
  const poses = new Map();
  const frames = [];
  const stamp = () => performance.now();
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  async function until(ok) {
    const deadline = stamp() + 8000;
    while (!ok()) {
      if (stamp() > deadline) throw new Error("No matching browser event");
      await wait(10);
    }
  }
  const key = (type, target = "stage") => $(target).dispatchEvent(new KeyboardEvent(type, {
    bubbles: true, cancelable: true, code: "KeyW", key: "w"
  }));
  if (location.search === "?sessions") {
    const report = data => socket.send(JSON.stringify({type: "report", ...data}));
    const eye = () => JSON.stringify(state.eye);
    try {
      await until(() => shown >= 3);
      const other = new WebSocket(socket.url);
      await until(() => other.readyState === WebSocket.CLOSED || other.readyState === WebSocket.OPEN);
      if (other.readyState !== WebSocket.CLOSED || socket.readyState !== WebSocket.OPEN)
        throw new Error("A second controller displaced the first");

      const start = eye();
      key("keydown");
      await until(() => eye() !== start);
      window.dispatchEvent(new Event("blur"));
      const stopped = eye();
      await wait(180);
      if (eye() !== stopped) throw new Error("Camera moved after focus loss");

      for (const freeze of [false, true]) {
        if (freeze) $("pause").click();
        else {
          key("keydown");
          await until(() => eye() !== stopped);
        }
        // Simulate a lost key release, then an extra press while offline.
        socket.close(1000);
        await until(() => !$("retry").hidden);
        const offline = eye();
        key("keydown");
        const staleKeys = held.size;
        $("retry").click();
        await until(() => shown && $("overlay").hidden);
        if (staleKeys) throw new Error("Flight keys persisted offline");
        await wait(180);
        if (eye() !== offline || paused !== freeze) throw new Error("Reconnect changed camera or pause");
        if (shown !== Number($("image").dataset.frame) || historyMs.length > shown)
          throw new Error("Previous frame numbers or telemetry persisted");
      }
      if (shown !== 1 || historyMs.length !== 1 || $("fps").textContent !== "–")
        throw new Error("Paused reconnect did not show exactly one fresh frame");
      report({second_rejected: true, drift: false, reconnects: 2, paused_png: await snapshot()});
    } catch (error) {
      report({error: String(error)});
    }
    return;
  }

  const median = data => {
    const values = [...data].sort((a, b) => a - b);
    const mid = Math.floor(values.length / 2);
    return (values[mid] + values[values.length - 1 - mid]) / 2;
  };
  let maxPending = 0;
  socket.send = raw => {
    const msg = JSON.parse(raw);
    if (msg.type === "frame") {
      maxPending = Math.max(maxPending, 1 + decoding + Number(header?.type === "frame"));
      poses.set(msg.seq, {sent: stamp(), eye: JSON.stringify(msg.state.eye),
                          ratio: msg.state.split ? msg.state.split_x : null});
    }
    send(raw);
  };
  let wrongDivider = 0, wrongPosition = 0;
  function checkLabels() {
    const pose = poses.get(Number($("image").dataset.frame));
    const bar = $("divider");
    if (bar.hidden !== (pose.ratio === null) || (!bar.hidden &&
        !(Math.abs(parseFloat(bar.style.left) - 100 * pose.ratio) < .001))) wrongDivider++;
    const xyz = JSON.parse(pose.eye).map(x => x.toFixed(2)).join("  ");
    if ($("position").textContent !== "XYZ  " + xyz) wrongPosition++;
  }
  new MutationObserver(() => {
    const seq = Number($("image").dataset.frame);
    frames.push({seq, now: stamp(), ...poses.get(seq)});
    checkLabels();
  }).observe($("image"), {attributes: true, attributeFilter: ["data-frame"]});

  async function snapshot() {
    const expected = Number($("image").dataset.frame);
    let payload, name;
    const makeURL = URL.createObjectURL;
    const click = HTMLAnchorElement.prototype.click;
    // Capture the same PNG the browser would save. Leave the downloads
    // directory untouched and compare the encoded frame marker directly.
    URL.createObjectURL = blob => {
      payload = blob;
      return makeURL.call(URL, blob);
    };
    HTMLAnchorElement.prototype.click = function () { name = this.download; };
    try {
      $("snapshot").click();
      await until(() => (name && payload) || !snapshotSeq);
      if (!payload) throw new Error("Snapshot unavailable: " + $("notice").textContent);
      const bitmap = await createImageBitmap(payload);
      const scratch = document.createElement("canvas").getContext("2d");
      scratch.drawImage(bitmap, 0, 0);
      bitmap.close();
      const rgba = scratch.getImageData(0, 0, 1, 1).data;
      if (name !== "pluma-workshop-" + expected + ".png" || rgba[0] !== expected % 256 ||
          rgba[1] !== 41 || rgba[2] !== 107) throw new Error("Snapshot does not match the displayed frame");
      return expected;
    } finally {
      URL.createObjectURL = makeURL;
      HTMLAnchorElement.prototype.click = click;
    }
  }

  try {
    await until(() => frames.length >= 22);
    const intervals = frames.slice(2, 22).map((f, i) => f.now - frames[i + 1].now);
    const roundTrips = frames.slice(2, 22).map(f => f.now - f.sent);
    const initialEye = JSON.stringify(state.eye);
    key("keydown");
    await wait(470);
    key("keyup");
    const stopTime = stamp();
    const stopped = JSON.stringify(state.eye);
    if (stopped === initialEye) throw new Error("W did not move the camera");
    await until(() => frames.filter(f => f.now > stopTime).length >= 6);
    const settled = frames.find(f => f.now > stopTime && f.eye === stopped);
    const drift = [...poses.values()].some(f => f.sent > stopTime && f.eye !== stopped);
    if (!settled || drift || JSON.stringify(state.eye) !== stopped) throw new Error("Camera drift after keyup");
    const sliderFlight = !key("keydown", "exposure");
    key("keyup", "exposure");
    const nudge = () => $("divider").dispatchEvent(new KeyboardEvent("keydown", {
      key: "ArrowRight", bubbles: true, cancelable: true
    }));
    $("split").click();
    await until(() => !$("divider").hidden);
    const initialRatio = state.split_x;
    nudge();
    if (state.split_x <= initialRatio) throw new Error("Divider did not move");
    await until(() => frames[frames.length - 1].ratio === state.split_x);
    const moving = await snapshot();
    const before = Number($("image").dataset.frame);
    nudge();  // A pending split edit must not move the line on the frozen image.
    $("pause").click();
    checkLabels();
    await wait(450);
    const late = Number($("image").dataset.frame) - before;
    checkLabels();
    const pausedShot = await snapshot();
    nudge();
    const editingShot = await snapshot();
    if (editingShot !== pausedShot) throw new Error("Wrong frame at the start of a paused edit");
    await until(() => frames[frames.length - 1].ratio === state.split_x);
    checkLabels();
    send(JSON.stringify({
      type: "report", interval_ms: median(intervals), round_trip_ms: median(roundTrips),
      release_to_display_ms: settled.now - stopTime, drift, late_after_pause: late,
      wrongDivider, wrongPosition, sliderFlight, maxPending, split: state.split_x,
      snapshots: [moving, pausedShot, editingShot]
    }));
  } catch (error) {
    send(JSON.stringify({type: "report", error: String(error)}));
  }
})();
