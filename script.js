
import {
  FilesetResolver,
  HandLandmarker,
  DrawingUtils
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/vision_bundle.mjs";

const video = document.getElementById("camera");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const status = document.getElementById("status");
const leftHandText = document.getElementById("leftHand");
const rightHandText = document.getElementById("rightHand");
const chordDisplay = document.getElementById("chordDisplay");
const strumText = document.getElementById("strumGesture");
const soundStatus = document.getElementById("soundStatus");
const placeholder = document.getElementById("placeholder");

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");

let landmarker = null;
let stream = null;
let animationId = null;
let lastVideoTime = -1;

let audioContext = null;
let masterGain = null;

const SMOOTHING = 0.28;
const STRUM_THRESHOLD = 0.035;
const STRUM_COOLDOWN = 260;

let smoothHands = {};
let previousWristY = null;
let lastStrumTime = 0;
let currentChord = "Em";
let lastChordChange = 0;

const chords = {
  Em: [82.41, 123.47, 164.81, 196.00, 246.94, 329.63],
  Am: [110.00, 164.81, 220.00, 261.63, 329.63, 440.00],
  C:  [130.81, 164.81, 196.00, 261.63, 329.63, 523.25],
  G:  [98.00, 146.83, 196.00, 246.94, 293.66, 392.00],
  D:  [146.83, 220.00, 293.66, 369.99, 440.00, 587.33]
};

// Create audio after the user presses START
function setupAudio() {
  if (!audioContext) {
    const AudioContextClass =
      window.AudioContext || window.webkitAudioContext;

    if (!AudioContextClass) {
      throw new Error("Web Audio is not supported");
    }

    audioContext = new AudioContextClass();
    masterGain = audioContext.createGain();
    masterGain.gain.value = 0.7;
    masterGain.connect(audioContext.destination);
  }

  return audioContext.resume();
}

// Play one plucked string
function pluckString(frequency, startAt) {
  const osc = audioContext.createOscillator();
  const gain = audioContext.createGain();
  const filter = audioContext.createBiquadFilter();

  osc.type = "triangle";
  osc.frequency.setValueAtTime(frequency, startAt);

  filter.type = "lowpass";
  filter.frequency.setValueAtTime(2400, startAt);

  gain.gain.setValueAtTime(0.0001, startAt);
  gain.gain.exponentialRampToValueAtTime(0.22, startAt + 0.012);
  gain.gain.exponentialRampToValueAtTime(0.0001, startAt + 1.5);

  osc.connect(filter);
  filter.connect(gain);
  gain.connect(masterGain);

  osc.start(startAt);
  osc.stop(startAt + 1.55);
}

// Strum all six strings
function playStrum(direction) {
  if (!audioContext || audioContext.state !== "running") return;

  const notes = chords[currentChord];
  const now = audioContext.currentTime;

  const orderedNotes = direction === "DOWN"
    ? notes
    : [...notes].reverse();

  orderedNotes.forEach((frequency, index) => {
    pluckString(frequency, now + index * 0.025);
  });

  soundStatus.textContent =
    "Sound: Playing " + currentChord + " " + direction;
}

// Detect extended fingers using fingertip and middle-joint positions
function countExtendedFingers(points) {
  const fingerPairs = [
    [8, 6],   // Index
    [12, 10], // Middle
    [16, 14], // Ring
    [20, 18]  // Pinky
  ];

  let count = 0;

  for (const [tip, joint] of fingerPairs) {
    if (points[tip].y < points[joint].y - 0.015) {
      count++;
    }
  }

  return count;
}

// Gesture to chord mapping
function getChordFromFingers(count) {
  const map = {
    0: "Em",
    1: "Am",
    2: "C",
    3: "G",
    4: "D"
  };

  return map[count] || "Em";
}

// Smooth landmark positions
function smoothLandmarks(points, handName) {
  const old = smoothHands[handName];

  if (!old) {
    smoothHands[handName] = points.map(p => ({
      x: p.x, y: p.y, z: p.z
    }));

    return smoothHands[handName];
  }

  const next = points.map((p, i) => ({
    x: old[i].x + (p.x - old[i].x) * SMOOTHING,
    y: old[i].y + (p.y - old[i].y) * SMOOTHING,
    z: old[i].z + (p.z - old[i].z) * SMOOTHING
  }));

  smoothHands[handName] = next;
  return next;
}

function drawHands(results) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const drawing = new DrawingUtils(ctx);

  leftHandText.textContent = "Left Hand: Not detected";
  rightHandText.textContent = "Right Hand: Not detected";

  if (!results.landmarks || results.landmarks.length === 0) {
    smoothHands = {};
    previousWristY = null;
    strumText.textContent = "Strumming: Waiting";
    return;
  }

  let foundRight = false;

  results.landmarks.forEach((rawPoints, index) => {
    const handName =
      results.handedness[index]?.[0]?.categoryName;

    if (handName !== "Left" && handName !== "Right") return;

    const points = smoothLandmarks(rawPoints, handName);

    drawing.drawConnectors(
      points,
      HandLandmarker.HAND_CONNECTIONS,
      { color: "#55e6c1", lineWidth: 3 }
    );

    drawing.drawLandmarks(points, {
      color: "#ffffff",
      fillColor: "#ffbd59",
      radius: 4
    });

    if (handName === "Left") {
      leftHandText.textContent = "Left Hand: Detected";

      const fingerCount = countExtendedFingers(points);
      const detectedChord = getChordFromFingers(fingerCount);

      const now = performance.now();

      if (
        detectedChord !== currentChord &&
        now - lastChordChange > 450
      ) {
        currentChord = detectedChord;
        lastChordChange = now;
        chordDisplay.textContent = "Chord: " + currentChord;
      }
    }

    if (handName === "Right") {
      foundRight = true;
      rightHandText.textContent = "Right Hand: Detected";

      const wristY = points[0].y;
      const now = performance.now();

      if (previousWristY !== null) {
        const movement = wristY - previousWristY;

        if (
          Math.abs(movement) > STRUM_THRESHOLD &&
          now - lastStrumTime > STRUM_COOLDOWN
        ) {
          const direction = movement > 0 ? "DOWN" : "UP";

          strumText.textContent = "Strumming: " + direction;
          playStrum(direction);

          lastStrumTime = now;
        }
      }

      previousWristY = wristY;
    }
  });

  if (!foundRight) {
    previousWristY = null;
    strumText.textContent = "Strumming: Waiting";
  }
}

function trackingLoop() {
  if (!stream || !landmarker) return;

  if (
    video.readyState >= 2 &&
    video.currentTime !== lastVideoTime
  ) {
    lastVideoTime = video.currentTime;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const results = landmarker.detectForVideo(
      video,
      performance.now()
    );

    drawHands(results);
  }

  animationId = requestAnimationFrame(trackingLoop);
}

async function loadAI() {
  status.textContent = "Loading AI...";

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm"
  );

  landmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "CPU"
    },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.55,
    minHandPresenceConfidence: 0.55,
    minTrackingConfidence: 0.55
  });
}

async function startGuitar() {
  try {
    startBtn.disabled = true;
    status.textContent = "Starting...";

    if (!window.isSecureContext) {
      throw new Error("HTTPS is required");
    }

    await setupAudio();

    if (!landmarker) {
      await loadAI();
    }

    status.textContent = "Requesting camera...";

    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "user",
        width: { ideal: 480 },
        height: { ideal: 360 },
        frameRate: { ideal: 24, max: 24 }
      }
    });

    video.srcObject = stream;
    await video.play();

    placeholder.style.display = "none";
    status.textContent = "Guitar Ready";

    smoothHands = {};
    previousWristY = null;
    lastVideoTime = -1;

    trackingLoop();

  } catch (error) {
    console.error(error);

    status.textContent =
      "ERROR: " + error.name + " - " + error.message;

    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      stream = null;
    }
  } finally {
    startBtn.disabled = false;
  }
}

function stopGuitar() {
  if (animationId) {
    cancelAnimationFrame(animationId);
    animationId = null;
  }

  if (stream) {
    stream.getTracks().forEach(track => track.stop());
    stream = null;
  }

  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  placeholder.style.display = "grid";

  status.textContent = "Stopped";
  leftHandText.textContent = "Left Hand: Not detected";
  rightHandText.textContent = "Right Hand: Not detected";
  strumText.textContent = "Strumming: Waiting";
  soundStatus.textContent = "Sound: Ready";

  smoothHands = {};
  previousWristY = null;
}

startBtn.addEventListener("click", startGuitar);
stopBtn.addEventListener("click", stopGuitar);
