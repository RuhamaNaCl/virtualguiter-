
import {
  FilesetResolver,
  HandLandmarker,
  DrawingUtils
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/vision_bundle.mjs";

// ===============================
// CONFIGURATION
// ===============================

const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm";

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const STRUM_COOLDOWN = 140;
const CHORD_FRAMES = 3;

// ===============================
// ELEMENTS
// ===============================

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
const opennessText = $("openness");
const soundStatus = $("soundStatus");

const startBtn = $("startBtn");
const stopBtn = $("stopBtn");
const testSoundBtn = $("testSoundBtn");
const swapBtn = $("swapBtn");
const sens = $("sens");

const drawing = new DrawingUtils(ctx);

function setText(el, value) {
  if (el.textContent !== value) {
    el.textContent = value;
  }
}

// ===============================
// SETTINGS
// ===============================

let swap = false;
let strumSpeed = 1.1;

try {
  swap = localStorage.getItem("swapHands") === "1";

  const savedSensitivity = localStorage.getItem("sens");

  if (savedSensitivity) {
    sens.value = savedSensitivity;
  }
} catch (e) {}

function updateSensitivity() {
  strumSpeed =
    2.0 - Number(sens.value) * 0.16;
}

function showSwap() {
  swapBtn.textContent =
    "SWAP HANDS: " + (swap ? "ON" : "OFF");
}

updateSensitivity();
showSwap();

swapBtn.addEventListener("click", () => {
  swap = !swap;

  try {
    localStorage.setItem(
      "swapHands",
      swap ? "1" : "0"
    );
  } catch (e) {}

  showSwap();
  resetTracking();
});

sens.addEventListener("input", () => {
  updateSensitivity();

  try {
    localStorage.setItem("sens", sens.value);
  } catch (e) {}
});

// ===============================
// GLOBAL STATE
// ===============================

let vision = null;
let landmarker = null;

let stream = null;
let running = false;

let usingGPU = true;
let switching = false;

let loopId = 0;
let lastVideoTime = -1;

let aspect = 4 / 3;

let audioContext = null;
let masterGain = null;

const pluckCache = new Map();

let smooth = {};

let prevO = null;
let prevT = 0;
let vel = 0;

let lastStrum = 0;
let gestureState = null;

let currentChord = "Em";
let candidate = "Em";
let candidateFrames = 0;

// ===============================
// GUITAR CHORDS
// ===============================

const chords = {

  Em: [
    82.41,
    123.47,
    164.81,
    196,
    246.94,
    329.63
  ],

  Am: [
    110,
    164.81,
    220,
    261.63,
    329.63,
    440
  ],

  C: [
    130.81,
    164.81,
    196,
    261.63,
    329.63,
    523.25
  ],

  G: [
    98,
    146.83,
    196,
    246.94,
    293.66,
    392
  ],

  D: [
    146.83,
    220,
    293.66,
    369.99,
    440,
    587.33
  ]

};

const chordByCount = [
  "Em",
  "Am",
  "C",
  "G",
  "D"
];

// ===============================
// AUDIO ENGINE
// ===============================

function getPluck(freq) {

  if (pluckCache.has(freq)) {
    return pluckCache.get(freq);
  }

  const sr = audioContext.sampleRate;

  const length = Math.floor(sr * 1.6);

  const n = Math.max(
    2,
    Math.round(sr / freq)
  );

  const ring = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    ring[i] = Math.random() * 2 - 1;
  }

  const buffer = audioContext.createBuffer(
    1,
    length,
    sr
  );

  const data = buffer.getChannelData(0);

  let p = 0;

  for (let i = 0; i < length; i++) {

    const q = (p + 1) % n;

    const v = ring[p];

    data[i] = v;

    ring[p] = (v + ring[q]) * 0.4975;

    p = q;
  }

  pluckCache.set(freq, buffer);

  return buffer;
}

// ===============================
// AUDIO INITIALIZATION
// ===============================

async function setupAudio() {

  if (!audioContext) {

    const AC =
      window.AudioContext ||
      window.webkitAudioContext;

    if (!AC) {
      throw new Error("Web Audio is not supported");
    }

    audioContext = new AC({
      latencyHint: "interactive"
    });

    masterGain = audioContext.createGain();

    masterGain.gain.value = 0.85;

    const compressor =
      audioContext.createDynamicsCompressor();

    compressor.threshold.value = -18;
    compressor.knee.value = 20;
    compressor.ratio.value = 4;
    compressor.attack.value = 0.003;
    compressor.release.value = 0.2;

    masterGain.connect(compressor);

    compressor.connect(audioContext.destination);
  }

  if (audioContext.state !== "running") {
    await audioContext.resume();
  }

  if (audioContext.state !== "running") {
    throw new Error("Audio is suspended");
  }

  // Prepare guitar strings
  Object.values(chords)
    .flat()
    .forEach(freq => getPluck(freq));

}

// ===============================
// PLAY ONE GUITAR STRING
// ===============================

function pluck(freq, when, volume) {

  const source = audioContext.createBufferSource();

  const gain = audioContext.createGain();

  source.buffer = getPluck(freq);

  gain.gain.setValueAtTime(
    volume,
    when
  );

  gain.gain.setTargetAtTime(
    0.0001,
    when + 0.12,
    0.45
  );

  source.connect(gain);

  gain.connect(masterGain);

  source.start(when);

  source.stop(when + 1.6);
}

// ===============================
// STRUM GUITAR
// ===============================

function playStrum(direction, speed) {

  if (!audioContext || audioContext.state !== "running") {

    setText(
      soundStatus,
      "Sound: Audio not ready"
    );

    return;
  }

  const notes =
    direction === "DOWN"
      ? chords[currentChord]
      : [...chords[currentChord]].reverse();

  const volume = Math.min(
    0.32,
    0.16 + speed * 0.018
  );

  const gap = Math.max(
    0.009,
    Math.min(
      0.035,
      0.04 - speed * 0.002
    )
  );

  const now = audioContext.currentTime + 0.015;

  notes.forEach((freq, index) => {

    pluck(
      freq,
      now + index * gap,
      volume
    );

  });

  setText(
    soundStatus,
    "Sound: Playing " +
    currentChord +
    " " +
    direction
  );

}

// ===============================
// TEST SOUND
// ===============================

async function testSound() {

  try {

    await setupAudio();

    const now =
      audioContext.currentTime + 0.02;

    chords.Em.forEach((freq, index) => {

      pluck(
        freq,
        now + index * 0.09,
        0.27
      );

    });

    setText(
      soundStatus,
      "Sound: Test Playing"
    );

  } catch (error) {

    console.error(error);

    setText(
      soundStatus,
      "Audio Error: " + error.message
    );

  }

}

// ===============================
// HAND GESTURE DETECTION
// ===============================

const FINGERS = [
  [8, 6],
  [12, 10],
  [16, 14],
  [20, 18]
];

const OPEN_PAIRS = [
  [8, 5],
  [12, 9],
  [16, 13],
  [20, 17]
];

function dist(a, b) {

  return Math.hypot(
    (a.x - b.x) * aspect,
    a.y - b.y
  );

}

// ===============================
// COUNT FINGERS
// ===============================

function countFingers(points) {

  let count = 0;

  for (const [tip, joint] of FINGERS) {

    const tipDistance =
      dist(points[tip], points[0]);

    const jointDistance =
      dist(points[joint], points[0]);

    if (tipDistance > jointDistance * 1.15) {
      count++;
    }

  }

  return count;

}

// ===============================
// HAND OPENNESS
// ===============================

function handOpenness(points) {

  let total = 0;

  for (const [tip, mcp] of OPEN_PAIRS) {

    total +=
      dist(points[tip], points[0]) /
      Math.max(
        0.001,
        dist(points[mcp], points[0])
      );

  }

  return total / 4;

}

// ===============================
// CHORD UPDATE
// ===============================

function updateChord(chord) {

  if (chord === currentChord) {

    candidate = chord;
    candidateFrames = 0;

    return;
  }

  if (chord === candidate) {

    candidateFrames++;

  } else {

    candidate = chord;
    candidateFrames = 1;

  }

  if (candidateFrames >= CHORD_FRAMES) {

    currentChord = chord;

    candidateFrames = 0;

    setText(
      chordDisplay,
      "Chord: " + currentChord
    );

  }

}

// ===============================
// STRUM DETECTION
// ===============================

// Open hand = UP
// Closed fist = DOWN

function detectStrum(points, now) {

  const openness = handOpenness(points);

  const percentage = Math.max(
    0,
    Math.min(
      100,
      Math.round((openness - 0.9) * 100)
    )
  );

  setText(
    opennessText,
    "Right hand open: " + percentage + "%"
  );

  // Sensitivity changes the transition thresholds.
  const band = Math.max(
    0.09,
    0.22 - Number(sens.value) * 0.015
  );

  const lowThreshold = 1.32 - band;
  const highThreshold = 1.32 + band;

  let newState = null;

  if (openness < lowThreshold) {

    newState = "CLOSED";

  } else if (openness > highThreshold) {

    newState = "OPEN";

  }

  // Establish initial hand state.
  if (gestureState === null) {

    if (newState !== null) {
      gestureState = newState;
    }

    prevO = openness;
    prevT = now;

    return;
  }

  // Calculate hand movement speed.
  if (prevO !== null) {

    const dt = (now - prevT) / 1000;

    if (dt > 0 && dt < 0.3) {

      const rawVelocity =
        (openness - prevO) / dt;

      vel =
        vel * 0.3 +
        rawVelocity * 0.7;

    }

  }

  prevO = openness;
  prevT = now;

  // No stable transition yet.
  if (newState === null) {
    return;
  }

  if (newState === gestureState) {
    return;
  }

  gestureState = newState;

  // Cooldown protection.
  if (now - lastStrum < STRUM_COOLDOWN) {
    return;
  }

  const direction =
    newState === "CLOSED"
      ? "DOWN"
      : "UP";

  lastStrum = now;

  setText(
    strumText,
    "Strumming: " + direction
  );

  // Play guitar.
  playStrum(
    direction,
    Math.max(
      strumSpeed,
      Math.abs(vel)
    )
  );

}

// ===============================
// DRAWING SMOOTHING
// ===============================

function smoothHand(name, points) {

  const old = smooth[name];

  if (!old) {

    smooth[name] = points.map(p => ({
      x: p.x,
      y: p.y,
      z: p.z
    }));

    return smooth[name];
  }

  for (let i = 0; i < points.length; i++) {

    const previous = old[i];
    const current = points[i];

    const amount = Math.min(
      1,
      0.5 +
      Math.hypot(
        current.x - previous.x,
        current.y - previous.y
      ) * 10
    );

    previous.x +=
      (current.x - previous.x) * amount;

    previous.y +=
      (current.y - previous.y) * amount;

    previous.z +=
      (current.z - previous.z) * amount;

  }

  return old;

}

// ===============================
// DRAW HAND
// ===============================

function drawHand(points) {

  drawing.drawConnectors(
    points,
    HandLandmarker.HAND_CONNECTIONS,
    {
      color: "#55e6c1",
      lineWidth: 3
    }
  );

  drawing.drawLandmarks(
    points,
    {
      color: "#ffffff",
      fillColor: "#ffbd59",
      radius: 4
    }
  );

}

// ===============================
// RESET TRACKING
// ===============================

function resetTracking() {

  smooth = {};

  prevO = null;
  prevT = 0;

  vel = 0;

  gestureState = null;

  lastStrum = 0;

  candidate = currentChord;
  candidateFrames = 0;

}

// ===============================
// HANDLE AI RESULTS
// ===============================

function handleResults(results, now) {

  ctx.clearRect(
    0,
    0,
    canvas.width,
    canvas.height
  );

  const hands = results.landmarks || [];

  let left = null;
  let right = null;

  if (hands.length >= 2) {

    const [a, b] =
      hands[0][0].x < hands[1][0].x
        ? [hands[0], hands[1]]
        : [hands[1], hands[0]];

    left = swap ? b : a;
    right = swap ? a : b;

  } else if (hands.length === 1) {

    const label =
      results.handedness?.[0]?.[0]?.categoryName;

    const isLeft =
      (label === "Left") !== swap;

    if (isLeft) {
      left = hands[0];
    } else {
      right = hands[0];
    }

  }

  // LEFT HAND
  if (left) {

    drawHand(
      smoothHand("left", left)
    );

    setText(
      leftHandText,
      "Left Hand: Detected"
    );

    const count = countFingers(left);

    updateChord(
      chordByCount[count]
    );

  } else {

    delete smooth.left;

    setText(
      leftHandText,
      "Left Hand: Not detected"
    );

  }

  // RIGHT HAND
  if (right) {

    drawHand(
      smoothHand("right", right)
    );

    setText(
      rightHandText,
      "Right Hand: Detected"
    );

    detectStrum(right, now);

  } else {

    delete smooth.right;

    prevO = null;
    prevT = 0;

    vel = 0;

    gestureState = null;

    setText(
      rightHandText,
      "Right Hand: Not detected"
    );

    setText(
      opennessText,
      "Right hand open: --"
    );

    setText(
      strumText,
      "Strumming: Waiting"
    );

  }

}

// ===============================
// TRACKING LOOP
// ===============================

function loop(id) {

  if (!running || id !== loopId) {
    return;
  }

  if (
    landmarker &&
    !switching &&
    video.readyState >= 2 &&
    video.currentTime !== lastVideoTime
  ) {

    lastVideoTime = video.currentTime;

    if (
      canvas.width !== video.videoWidth ||
      canvas.height !== video.videoHeight
    ) {

      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;

    }

    const now = performance.now();

    try {

      const results =
        landmarker.detectForVideo(video, now);

      handleResults(results, now);

    } catch (error) {

      console.error(error);

      fallbackToCPU();

    }

  }

  const again = () => loop(id);

  if (video.requestVideoFrameCallback) {

    video.requestVideoFrameCallback(again);

  } else {

    requestAnimationFrame(again);

  }

}

// ===============================
// LOAD MEDIAPIPE AI
// ===============================

async function createLandmarker(delegate) {

  return HandLandmarker.createFromOptions(
    vision,
    {
      baseOptions: {
        modelAssetPath: MODEL_URL,
        delegate
      },

      runningMode: "VIDEO",

      numHands: 2,

      minHandDetectionConfidence: 0.5,

      minHandPresenceConfidence: 0.5,

      minTrackingConfidence: 0.5

    }
  );

}

async function loadAI() {

  vision = await FilesetResolver.forVisionTasks(
    WASM_URL
  );

  try {

    landmarker =
      await createLandmarker("GPU");

    usingGPU = true;

  } catch (error) {

    console.warn(
      "GPU unavailable. Switching to CPU.",
      error
    );

    landmarker =
      await createLandmarker("CPU");

    usingGPU = false;

  }

}

// ===============================
// CPU FALLBACK
// ===============================

async function fallbackToCPU() {

  if (!usingGPU || switching) {
    return;
  }

  switching = true;

  usingGPU = false;

  setText(
    status,
    "Switching to CPU..."
  );

  try {

    landmarker =
      await createLandmarker("CPU");

    setText(
      status,
      "Guitar Ready"
    );

  } catch (error) {

    setText(
      status,
      "ERROR: " + error.message
    );

  }

  switching = false;

}

// ===============================
// CAMERA CONTROL
// ===============================

function stopStream() {

  if (stream) {

    stream.getTracks().forEach(track => {
      track.stop();
    });

    stream = null;

  }

}

// ===============================
// START GUITAR
// ===============================

async function startGuitar() {

  if (running) {
    return;
  }

  startBtn.disabled = true;

  try {

    setText(
      status,
      "Starting..."
    );

    if (!window.isSecureContext) {

      throw new Error(
        "HTTPS required. Use a secure website."
      );

    }

    // Initialize audio from the START click.
    try {

      await setupAudio();

      setText(
        soundStatus,
        "Sound: Audio Ready"
      );

    } catch (error) {

      setText(
        soundStatus,
        "Audio Error: " + error.message
      );

    }

    // Load AI.
    if (!landmarker) {

      setText(
        status,
        "Loading AI..."
      );

      await loadAI();

    }

    // Request camera.
    setText(
      status,
      "Requesting Camera..."
    );

    stream =
      await navigator.mediaDevices.getUserMedia({

        audio: false,

        video: {
          facingMode: "user",

          width: {
            ideal: 480
          },

          height: {
            ideal: 360
          },

          frameRate: {
            ideal: 30
          }

        }

      });

    video.srcObject = stream;

    await video.play();

    aspect =
      video.videoWidth / video.videoHeight;

    cameraBox.style.aspectRatio =
      video.videoWidth + " / " + video.videoHeight;

    placeholder.style.display = "none";

    resetTracking();

    lastVideoTime = -1;

    running = true;

    setText(
      status,
      "Guitar Ready"
    );

    loop(++loopId);

  } catch (error) {

    console.error(error);

    setText(
      status,
      "ERROR: " +
      error.name +
      " - " +
      error.message
    );

    stopStream();

  } finally {

    startBtn.disabled = false;

  }

}

// ===============================
// STOP GUITAR
// ===============================

function stopGuitar() {

  running = false;

  loopId++;

  stopStream();

  video.pause();

  video.srcObject = null;

  ctx.clearRect(
    0,
    0,
    canvas.width,
    canvas.height
  );

  placeholder.style.display = "grid";

  resetTracking();

  setText(
    status,
    "Stopped"
  );

  setText(
    leftHandText,
    "Left Hand: Not detected"
  );

  setText(
    rightHandText,
    "Right Hand: Not detected"
  );

  setText(
    opennessText,
    "Right hand open: --"
  );

  setText(
    strumText,
    "Strumming: Waiting"
  );

  setText(
    soundStatus,
    "Sound: Ready"
  );

}

// ===============================
// BUTTON EVENTS
// ===============================

startBtn.addEventListener(
  "click",
  startGuitar
);

stopBtn.addEventListener(
  "click",
  stopGuitar
);

testSoundBtn.addEventListener(
  "click",
  testSound
);

// ===============================
// INITIAL STATUS
// ===============================

setText(
  status,
  "Ready - Press START"
);
                      
