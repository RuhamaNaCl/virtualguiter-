import {
  FilesetResolver,
  HandLandmarker,
  DrawingUtils
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/vision_bundle.mjs";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// ---------- Tunables ----------
const SWAP_HANDS = true;      // single-hand label fix (front camera). If hands are reversed, set false
const STRUM_SPEED = 0.8;      // screen-heights per second needed to trigger a strum (lower = more sensitive)
const STRUM_COOLDOWN = 140;   // ms between strums
const CHORD_FRAMES = 4;       // frames a new chord must be stable before switching

// ---------- Elements ----------
const $ = id => document.getElementById(id);
const video = $("camera");
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const cameraBox = $("cameraBox");
const placeholder = $("placeholder");
const status = $("status");
const leftHandText = $("leftHand");
const rightHandText = $("rightHand");
const chordDisplay = $("chordDisplay");
const strumText = $("strumGesture");
const soundStatus = $("soundStatus");
const startBtn = $("startBtn");
const stopBtn = $("stopBtn");
const testSoundBtn = $("testSoundBtn");

const drawing = new DrawingUtils(ctx);
const setText = (el, t) => { if (el.textContent !== t) el.textContent = t; };

// ---------- State ----------
let vision = null;
let landmarker = null;
let usingGPU = true;
let switching = false;
let stream = null;
let running = false;
let loopId = 0;
let lastVideoTime = -1;
let aspect = 4 / 3;

let audioContext = null;
let masterGain = null;
const pluckCache = new Map();

let smooth = {};
let prevY = null, prevT = 0, vel = 0, armed = true, lastStrum = 0;
let currentChord = "Em", candidate = "Em", candidateFrames = 0;

const chords = {
  Em: [82.41, 123.47, 164.81, 196, 246.94, 329.63],
  Am: [110, 164.81, 220, 261.63, 329.63, 440],
  C: [130.81, 164.81, 196, 261.63, 329.63, 523.25],
  G: [98, 146.83, 196, 246.94, 293.66, 392],
  D: [146.83, 220, 293.66, 369.99, 440, 587.33]
};
const chordByCount = ["Em", "Am", "C", "G", "D"];

// ---------- Audio (Karplus-Strong guitar string) ----------
function getPluck(freq) {
  let buf = pluckCache.get(freq);
  if (buf) return buf;

  const sr = audioContext.sampleRate;
  const len = Math.floor(sr * 1.6);
  const n = Math.max(2, Math.round(sr / freq));
  const ring = new Float32Array(n);
  for (let i = 0; i < n; i++) ring[i] = Math.random() * 2 - 1;

  buf = audioContext.createBuffer(1, len, sr);
  const data = buf.getChannelData(0);
  let p = 0;
  for (let i = 0; i < len; i++) {
    const q = (p + 1) % n;
    const v = ring[p];
    data[i] = v;
    ring[p] = (v + ring[q]) * 0.4975;
    p = q;
  }
  pluckCache.set(freq, buf);
  return buf;
}

async function setupAudio() {
  if (!audioContext) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) throw new Error("Web Audio unavailable");
    audioContext = new AC();

    const compressor = audioContext.createDynamicsCompressor();
    masterGain = audioContext.createGain();
    masterGain.gain.value = 0.8;
    masterGain.connect(compressor);
    compressor.connect(audioContext.destination);
  }
  if (audioContext.state !== "running") await audioContext.resume();
  if (audioContext.state !== "running") throw new Error("Audio could not start");

  Object.values(chords).flat().forEach(getPluck); // pre-build all strings
}

function pluck(freq, when, vol) {
  const src = audioContext.createBufferSource();
  const gain = audioContext.createGain();
  src.buffer = getPluck(freq);
  gain.gain.setValueAtTime(vol, when);
  gain.gain.setValueAtTime(vol, when + 1.2);
  gain.gain.linearRampToValueAtTime(0, when + 1.55);
  src.connect(gain);
  gain.connect(masterGain);
  src.start(when);
}

function playStrum(direction, speed) {
  if (!audioContext || audioContext.state !== "running") {
    setText(soundStatus, "Sound: Audio not ready");
    return;
  }
  const notes = direction === "DOWN"
    ? chords[currentChord]
    : [...chords[currentChord]].reverse();
  const vol = Math.min(0.28, 0.14 + speed * 0.06);
  const now = audioContext.currentTime + 0.005;
  notes.forEach((f, i) => pluck(f, now + i * 0.022, vol));
  setText(soundStatus, "Sound: " + currentChord + " " + direction);
}

async function testSound() {
  try {
    await setupAudio();
    const now = audioContext.currentTime + 0.005;
    chords.Em.forEach((f, i) => pluck(f, now + i * 0.08, 0.25));
    setText(soundStatus, "Sound: Test Playing");
  } catch (e) {
    setText(soundStatus, "Audio Error: " + e.message);
    console.error(e);
  }
}

// ---------- Gestures ----------
const FINGERS = [[8, 6], [12, 10], [16, 14], [20, 18]];

function dist(a, b) {
  return Math.hypot((a.x - b.x) * aspect, a.y - b.y);
}

// Rotation-independent: finger is open if tip is farther from wrist than the middle joint
function countFingers(p) {
  let c = 0;
  for (const [tip, joint] of FINGERS) {
    if (dist(p[tip], p[0]) > dist(p[joint], p[0]) * 1.15) c++;
  }
  return c;
}

function updateChord(chord) {
  if (chord === currentChord) { candidateFrames = 0; return; }
  if (chord === candidate) {
    if (++candidateFrames >= CHORD_FRAMES) {
      currentChord = chord;
      candidateFrames = 0;
      setText(chordDisplay, "Chord: " + currentChord);
    }
  } else {
    candidate = chord;
    candidateFrames = 1;
  }
}

function detectStrum(p, now) {
  const y = (p[0].y + p[5].y + p[9].y + p[13].y + p[17].y) / 5; // palm center
  if (prevY !== null) {
    const dt = (now - prevT) / 1000;
    if (dt > 0 && dt < 0.2) {
      vel = vel * 0.5 + ((y - prevY) / dt) * 0.5;
      const speed = Math.abs(vel);

      if (!armed && speed < STRUM_SPEED * 0.4) armed = true;

      if (armed && speed > STRUM_SPEED && now - lastStrum > STRUM_COOLDOWN) {
        const direction = vel > 0 ? "DOWN" : "UP";
        setText(strumText, "Strumming: " + direction);
        playStrum(direction, speed);
        armed = false;
        lastStrum = now;
      }
    }
  }
  prevY = y;
  prevT = now;
}

// ---------- Smoothing (adaptive: smooth when still, fast when moving) ----------
function smoothHand(name, pts) {
  const old = smooth[name];
  if (!old) {
    return (smooth[name] = pts.map(p => ({ x: p.x, y: p.y, z: p.z })));
  }
  for (let i = 0; i < pts.length; i++) {
    const o = old[i], p = pts[i];
    const a = Math.min(1, 0.4 + Math.hypot(p.x - o.x, p.y - o.y) * 10);
    o.x += (p.x - o.x) * a;
    o.y += (p.y - o.y) * a;
    o.z += (p.z - o.z) * a;
  }
  return old;
}

function drawHand(p) {
  drawing.drawConnectors(p, HandLandmarker.HAND_CONNECTIONS, {
    color: "#55e6c1",
    lineWidth: 3
  });
  drawing.drawLandmarks(p, {
    color: "#ffffff",
    fillColor: "#ffbd59",
    radius: 4
  });
}

function resetTracking() {
  smooth = {};
  prevY = null;
  vel = 0;
  armed = true;
  candidateFrames = 0;
}

function handleResults(res, now) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const hands = res.landmarks || [];
  let left = null, right = null;

  if (hands.length >= 2) {
    // Two hands: use screen position (mirrored view). Your right hand = right side of screen.
    const [a, b] = hands[0][0].x < hands[1][0].x
      ? [hands[0], hands[1]]
      : [hands[1], hands[0]];
    right = a;
    left = b;
  } else if (hands.length === 1) {
    let label = res.handedness[0]?.[0]?.categoryName;
    if (SWAP_HANDS) label = label === "Left" ? "Right" : "Left";
    if (label === "Left") left = hands[0];
    else right = hands[0];
  }

  if (left) {
    const p = smoothHand("left", left);
    drawHand(p);
    setText(leftHandText, "Left Hand: Detected");
    updateChord(chordByCount[countFingers(p)]);
  } else {
    delete smooth.left;
    setText(leftHandText, "Left Hand: Not detected");
  }

  if (right) {
    const p = smoothHand("right", right);
    drawHand(p);
    setText(rightHandText, "Right Hand: Detected");
    detectStrum(p, now);
  } else {
    delete smooth.right;
    prevY = null;
    vel = 0;
    armed = true;
    setText(rightHandText, "Right Hand: Not detected");
    setText(strumText, "Strumming: Waiting");
  }
}

// ---------- Tracking loop ----------
function loop(id) {
  if (!running || id !== loopId) return;

  if (landmarker && !switching && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;

    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

    const t = performance.now();
    try {
      handleResults(landmarker.detectForVideo(video, t), t);
    } catch (e) {
      console.error(e);
      fallbackToCPU();
    }
  }

  const again = () => loop(id);
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(again);
  else requestAnimationFrame(again);
}

// ---------- AI loading ----------
function createLandmarker(delegate) {
  return HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5
  });
}

async function loadAI() {
  vision = await FilesetResolver.forVisionTasks(WASM_URL);
  try {
    landmarker = await createLandmarker("GPU");
    usingGPU = true;
  } catch (e) {
    console.warn("GPU failed, using CPU", e);
    landmarker = await createLandmarker("CPU");
    usingGPU = false;
  }
}

async function fallbackToCPU() {
  if (!usingGPU || switching) return;
  switching = true;
  usingGPU = false;
  setText(status, "Switching to CPU...");
  try {
    landmarker = await createLandmarker("CPU");
    setText(status, "Guitar Ready");
  } catch (e) {
    setText(status, "ERROR: " + e.message);
  }
  switching = false;
}

// ---------- Start / Stop ----------
function stopStream() {
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
}

async function startGuitar() {
  if (running) return;
  startBtn.disabled = true;

  try {
    setText(status, "Starting...");
    if (!window.isSecureContext) throw new Error("HTTPS required");

    // Must happen inside the button tap
    try {
      await setupAudio();
    } catch (e) {
      setText(soundStatus, "Audio Error: " + e.message);
    }

    if (!landmarker) {
      setText(status, "Loading AI...");
      await loadAI();
    }

    setText(status, "Requesting camera...");
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "user",
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 30 }
      }
    });

    video.srcObject = stream;
    await video.play();

    aspect = video.videoWidth / video.videoHeight;
    cameraBox.style.aspectRatio = video.videoWidth + " / " + video.videoHeight;
    placeholder.style.display = "none";

    resetTracking();
    lastVideoTime = -1;
    running = true;
    setText(status, "Guitar Ready");
    loop(++loopId);
  } catch (error) {
    console.error(error);
    setText(status, "ERROR: " + error.name + " - " + error.message);
    stopStream();
  } finally {
    startBtn.disabled = false;
  }
}

function stopGuitar() {
  running = false;
  loopId++;
  stopStream();

  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  placeholder.style.display = "grid";

  resetTracking();
  setText(status, "Stopped");
  setText(leftHandText, "Left Hand: Not detected");
  setText(rightHandText, "Right Hand: Not detected");
  setText(strumText, "Strumming: Waiting");
  setText(soundStatus, "Sound: Ready");
}

startBtn.addEventListener("click", startGuitar);
stopBtn.addEventListener("click", stopGuitar);
testSoundBtn.addEventListener("click", testSound);

setText(status, "Ready - press START");
  
