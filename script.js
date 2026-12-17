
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

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");

let handLandmarker = null;
let cameraStream = null;
let animationId = null;
let lastVideoTime = -1;

console.log("Virtual Guitar JS Loaded");

status.textContent = "JavaScript Loaded";

async function loadAI() {

  status.textContent = "Loading AI Model...";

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

  console.log("AI Model Ready");
}

function drawHands(results) {

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const drawing = new DrawingUtils(ctx);

  leftHand.textContent = "Left Hand: Not detected";
  rightHand.textContent = "Right Hand: Not detected";

  results.landmarks.forEach((landmarks, index) => {

    const handName =
      results.handedness[index]?.[0]?.categoryName;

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

    if (
      canvas.width !== video.videoWidth ||
      canvas.height !== video.videoHeight
    ) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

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

    status.textContent = "Starting Camera...";

    if (!window.isSecureContext) {
      throw new Error("HTTPS Required");
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera API Unavailable");
    }

    if (!handLandmarker) {
      await loadAI();
    }

    status.textContent = "Requesting Camera...";

    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "user",
        width: { ideal: 480 },
        height: { ideal: 360 },
        frameRate: { ideal: 24, max: 24 }
      }
    });

    video.srcObject = cameraStream;

    await video.play();

    placeholder.style.display = "none";

    status.textContent = "Tracking Active";

    lastVideoTime = -1;

    trackingLoop();

  } catch (error) {

    console.error("Virtual Guitar Error:", error);

    status.textContent =
      "ERROR: " + error.name + " - " + error.message;

    if (cameraStream) {
      cameraStream.getTracks().forEach(track => track.stop());
      cameraStream = null;
    }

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

  status.textContent = "Camera Stopped";

  leftHand.textContent = "Left Hand: Not detected";
  rightHand.textContent = "Right Hand: Not detected";
}

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);

console.log("Camera Controls Initialized");
      
