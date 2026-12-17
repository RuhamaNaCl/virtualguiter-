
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
const testSoundBtn = document.getElementById("testSoundBtn");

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
  Em: [82.41, 123.47, 164.81, 196, 246.94, 329.63],
  Am: [110, 164.81, 220, 261.63, 329.63, 440],
  C: [130.81, 164.81, 196, 261.63, 329.63, 523.25],
  G: [98, 146.83, 196, 246.94, 293.66, 392],
  D: [146.83, 220, 293.66, 369.99, 440, 587.33]
};

// AUDIO SETUP
async function setupAudio() {
  if (!audioContext) {
    const AudioClass =
      window.AudioContext || window.webkitAudioContext;

    if (!AudioClass) {
      throw new Error("Web Audio unavailable");
    }

    audioContext = new AudioClass();

    masterGain = audioContext.createGain();
    masterGain.gain.value = 0.7;
    masterGain.connect(audioContext.destination);
  }

  if (audioContext.state !== "running") {
    await audioContext.resume();
  }

  if (audioContext.state !== "running") {
    throw new Error("Audio could not start");
  }
}

// GUITAR STRING SOUND
function pluckString(frequency, startAt, volume = 0.22) {
  const osc = audioContext.createOscillator();
  const gain = audioContext.createGain();
  const filter = audioContext.createBiquadFilter();

  osc.type = "triangle";
  osc.frequency.setValueAtTime(frequency, startAt);

  filter.type = "lowpass";
  filter.frequency.setValueAtTime(2400, startAt);

  gain.gain.setValueAtTime(0.0001, startAt);
  gain.gain.exponentialRampToValueAtTime(
    volume,
    startAt + 0.012
  );
  gain.gain.exponentialRampToValueAtTime(
    0.0001,
    startAt + 1.5
  );

  osc.connect(filter);
  filter.connect(gain);
  gain.connect(masterGain);

  osc.start(startAt);
  osc.stop(startAt + 1.55);
}

function playStrum(direction) {
  if (!audioContext || audioContext.state !== "running") {
    soundStatus.textContent = "Sound: Audio not ready";
    return;
  }

  const notes = direction === "DOWN"
    ? chords[currentChord]
    : [...chords[currentChord]].reverse();

  const now = audioContext.currentTime;

  notes.forEach((frequency, index) => {
    pluckString(frequency, now + index * 0.035);
  });

  soundStatus.textContent =
    "Sound: " + currentChord + " " + direction;
}

// TEST SOUND
async function testSound() {
  try {
    await setupAudio();

    const now = audioContext.currentTime;

    // Six strings, one after another
    chords.Em.forEach((frequency, index) => {
      pluckString(frequency, now + index * 0.08);
    });

    soundStatus.textContent = "Sound: Test Playing";
  } catch (error) {
    soundStatus.textContent =
      "Audio Error: " + error.message;
    console.error(error);
  }
}

// FINGER COUNT
function countExtendedFingers(points) {
  const pairs = [
    [8, 6],
    [12, 10],
    [16, 14],
    [20, 18]
  ];

  let count = 0;

  for (const [tip, joint] of pairs) {
    if (points[tip].y < points[joint].y - 0.015) {
      count++;
    }
  }

  return count;
}

function getChord(count) {
  return {
    0: "Em",
    1: "Am",
    2: "C",
    3: "G",
    4: "D"
  }[count] || "Em";
}

// LANDMARK SMOOTHING
function smoothLandmarks(points, name) {
  const old = smoothHands[name];

  if (!old) {
    smoothHands[name] = points.map(p => ({
      x: p.x,
      y: p.y,
      z: p.z
    }));

    return smoothHands[name];
  }

  const next = points.map((p, i) => ({
    x: old[i].x + (p.x - old[i].x) * SMOOTHING,
    y: old[i].y + (p.y - old[i].y) * SMOOTHING,
    z: old[i].z + (p.z - old[i].z) * SMOOTHING
  }));

  smoothHands[name] = next;
  return next;
}

// DRAW + GESTURE DETECTION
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
    const name =
      results.handedness[index]?.[0]?.categoryName;

    if (name !== "Left" && name !== "Right") return;

    const points = smoothLandmarks(rawPoints, name);

    drawing.drawConnectors(
      points,
      HandLandmarker.HAND_CONNECTIONS,
      {
        color: "#55e6c1",
        lineWidth: 3
      }
    );

    drawing.drawLandmarks(points, {
      color: "#ffffff",
      fillColor: "#ffbd59",
      radius: 4
    });

    if (name === "Left") {
      leftHandText.textContent = "Left Hand: Detected";

      const detectedChord = getChord(
        countExtendedFingers(points)
      );

      const now = performance.now();

      if (
        detectedChord !== currentChord &&
        now - lastChordChange > 450
      ) {
        currentChord = detectedChord;
        lastChordChange = now;
        chordDisplay.textContent =
          "Chord: " + currentChord;
      }
    }

    if (name === "Right") {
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
          const direction =
            movement > 0 ? "DOWN" : "UP";

          strumText.textContent =
            "Strumming: " + direction;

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

// TRACKING LOOP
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

// LOAD AI
async function loadAI() {
  status.textContent = "Loading AI...";

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm"
  );

  landmarker = await HandLandmarker.createFromOptions(
    vision,
    {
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
    }
  );
}

// START
async function startGuitar() {
  try {
    startBtn.disabled = true;
    status.textContent = "Starting...";

    if (!window.isSecureContext) {
      throw new Error("HTTPS required");
    }

    // Audio starts from this button click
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

// STOP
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

// BUTTONS
startBtn.addEventListener("click", startGuitar);
stopBtn.addEventListener("click", stopGuitar);
testSoundBtn.addEventListener("click", testSound);

status.textContent = "JavaScript Loaded";
  
