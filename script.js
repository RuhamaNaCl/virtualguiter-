
import {
  FilesetResolver,
  HandLandmarker,
  DrawingUtils
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/vision_bundle.mjs";

const video = document.getElementById("camera");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const status = document.getElementById("status");
const leftHand = document.getElementById("leftHand");
const rightHand = document.getElementById("rightHand");
const placeholder = document.getElementById("placeholder");
const strumGesture = document.getElementById("strumGesture");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");

let handLandmarker = null;

let previousLandmarks = [];
let previousRightWristY = null;
let lastStrumTime = 0;

let lastDetectionTime = 0;

const SMOOTHING = 0.35;
const STRUM_THRESHOLD = 0.018;
const STRUM_COOLDOWN = 300;

let cameraStream = null;
let animationId = null;
let lastVideoTime = -1;

async function loadAI() {

  status.textContent = "System: Loading AI...";

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm"
  );

  handLandmarker = await HandLandmarker.createFromOptions(
    vision,
    {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "CPU"
      },

      runningMode: "VIDEO",
      numHands: 2,

      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5
    }
  );

  status.textContent = "System: AI Ready";
}

function drawHands(results) {

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const drawing = new DrawingUtils(ctx);

  leftHand.textContent = "Left Hand: Not detected";
  rightHand.textContent = "Right Hand: Not detected";

  if (!results.landmarks) return;

  
results.landmarks.forEach((rawLandmarks, index) => {

  if (!previousLandmarks[index]) {
    previousLandmarks[index] = rawLandmarks.map(p => ({...p}));
  }

  const landmarks = rawLandmarks.map((point, i) => {

    const old = previousLandmarks[index][i];

    const smooth = {
      x: old.x + (point.x - old.x) * SMOOTHING,
      y: old.y + (point.y - old.y) * SMOOTHING,
      z: old.z + (point.z - old.z) * SMOOTHING
    };

    previousLandmarks[index][i] = smooth;

    return smooth;
  });
  
    const handInfo = results.handedness[index]?.[0];
    const handName = handInfo?.categoryName || "Unknown";
  
if (handName === "Right") {

  const wristY = landmarks[0].y;
  const now = performance.now();

  if (previousRightWristY !== null) {

    const movement = wristY - previousRightWristY;

    if (now - lastStrumTime > STRUM_COOLDOWN) {

      if (movement > STRUM_THRESHOLD) {

        strumGesture.textContent = "DOWN ↓";
        lastStrumTime = now;

      } else if (movement < -STRUM_THRESHOLD) {

        strumGesture.textContent = "UP ↑";
        lastStrumTime = now;

      }

    }
  }

  previousRightWristY = wristY;
                 }
  

    drawing.drawConnectors(
      landmarks,
      HandLandmarker.HAND_CONNECTIONS,
      {
        color: "#55e6c1",
        lineWidth: 3
      }
    );

    drawing.drawLandmarks(
      landmarks,
      {
        color: "#ffffff",
        fillColor: "#ffbd59",
        lineWidth: 1,
        radius: 4
      }
    );

    if (handName === "Left") {
      leftHand.textContent = "Left Hand: Detected";
    }

    if (handName === "Right") {
      rightHand.textContent = "Right Hand: Detected";
    }

  });
}

function trackingLoop() {

  if (!cameraStream || !handLandmarker) return;

  if (
    video.readyState >= 2 &&
    video.currentTime !== lastVideoTime
  ) {

    lastVideoTime = video.currentTime;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const results = handLandmarker.detectForVideo(
      video,
      performance.now()
    );

    drawHands(results);
  }

  animationId = requestAnimationFrame(trackingLoop);
}

async function startCamera() {

  try {

    startBtn.disabled = true;

    if (!handLandmarker) {
      await loadAI();
    }

    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 480 },
height: { ideal: 360 },
frameRate: { ideal: 24, max: 24 }
      audio: false
    });

    video.srcObject = cameraStream;

    await video.play();

    placeholder.style.display = "none";

    status.textContent = "System: Tracking Active";

    lastVideoTime = -1;

    trackingLoop();

  } catch (error) {

    status.textContent = "Error: " + error.message;

    console.error(error);

  } finally {

    startBtn.disabled = false;

  }
}

function stopCamera() {

  if (animationId) {
    cancelAnimationFrame(animationId);
    animationId = null;
  }

  if (cameraStream) {
    cameraStream.getTracks().forEach(track => track.stop());
    cameraStream = null;
  }

  video.srcObject = null;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  placeholder.style.display = "grid";

  status.textContent = "System: Camera Stopped";

  leftHand.textContent = "Left Hand: Not detected";
  rightHand.textContent = "Right Hand: Not detected";
}

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);
                            
