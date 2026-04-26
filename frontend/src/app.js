const apiPrefix = "/api";
const sessionId = crypto.randomUUID();

const elements = {
  video: document.getElementById("video"),
  prediction: document.getElementById("prediction"),
  smoothed: document.getElementById("smoothed"),
  confidence: document.getElementById("confidence"),
  phrase: document.getElementById("phrase"),
  topPredictions: document.getElementById("topPredictions"),
  textInput: document.getElementById("textInput"),
  signImage: document.getElementById("signImage"),
  signLabel: document.getElementById("signLabel"),
  sequence: document.getElementById("sequence"),
  library: document.getElementById("library"),
  startCamera: document.getElementById("startCamera"),
  speakBtn: document.getElementById("speakBtn"),
  convertBtn: document.getElementById("convertBtn"),
  librarySearch: document.getElementById("librarySearch"),
};

const captureCanvas = document.createElement("canvas");
captureCanvas.width = 160;
captureCanvas.height = 160;

const state = {
  stream: null,
  loopId: null,
  libraryItems: [],
};

async function request(path, options = {}) {
  const response = await fetch(`${apiPrefix}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    throw new Error(await response.text());
  }
  return response.json();
}

function drawPredictions(items) {
  elements.topPredictions.innerHTML = "";
  items.forEach((item) => {
    const chip = document.createElement("span");
    chip.innerText = `${item.label} ${Math.round(item.score * 100)}%`;
    elements.topPredictions.appendChild(chip);
  });
}

async function startCamera() {
  if (state.stream) {
    return;
  }
  state.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
  elements.video.srcObject = state.stream;
  runInferenceLoop();
}

function runInferenceLoop() {
  const ctx = captureCanvas.getContext("2d");
  const step = async () => {
    if (!state.stream || elements.video.readyState < 2) {
      state.loopId = setTimeout(step, 80);
      return;
    }
    ctx.drawImage(elements.video, 0, 0, captureCanvas.width, captureCanvas.height);
    const image = captureCanvas.toDataURL("image/jpeg", 0.82);
    try {
      const payload = await request("/predict", {
        method: "POST",
        body: JSON.stringify({ image, session_id: sessionId, language: "en" }),
      });
      if (payload.label === "NO_HAND") {
        elements.prediction.innerText = "No hand";
        elements.smoothed.innerText = "No hand";
        elements.confidence.innerText = "-";
      } else if (payload.label === "UNCERTAIN") {
        elements.prediction.innerText = "Uncertain";
        elements.smoothed.innerText = payload.smoothed_label;
        elements.confidence.innerText = `${Math.round(payload.confidence * 100)}%`;
      } else {
        elements.prediction.innerText = payload.label;
        elements.smoothed.innerText = payload.smoothed_label;
        elements.confidence.innerText = `${Math.round(payload.confidence * 100)}%`;
      }
      elements.phrase.innerText = payload.translated_phrase || "No characters yet";
      drawPredictions(payload.top_predictions || []);
    } catch (error) {
      elements.prediction.innerText = "Error";
    }
    state.loopId = setTimeout(step, 90);
  };
  step();
}

async function convertTextToSign() {
  const text = elements.textInput.value.trim();
  if (!text) {
    return;
  }
  const payload = await request("/text-to-sign", {
    method: "POST",
    body: JSON.stringify({ text, language: "en" }),
  });
  elements.sequence.innerHTML = "";
  if (payload.sequence.length) {
    elements.signImage.src = payload.sequence[0].image;
    elements.signLabel.innerText = payload.sequence[0].token;
  } else {
    elements.signImage.removeAttribute("src");
    elements.signLabel.innerText = "-";
  }
  payload.sequence.forEach((item) => {
    const chip = document.createElement("span");
    chip.innerText = item.token;
    chip.onclick = () => {
      elements.signImage.src = item.image;
      elements.signLabel.innerText = item.token;
    };
    elements.sequence.appendChild(chip);
  });
}

function speakPhrase() {
  if (!("speechSynthesis" in window)) {
    return;
  }
  const utterance = new SpeechSynthesisUtterance(elements.phrase.innerText);
  speechSynthesis.cancel();
  speechSynthesis.speak(utterance);
}

function renderLibrary(filterText = "") {
  const filter = filterText.trim().toUpperCase();
  elements.library.innerHTML = "";
  state.libraryItems
    .filter((item) => item.token.includes(filter))
    .forEach((item) => {
      const card = document.createElement("div");
      card.className = "lib-item";
      const img = document.createElement("img");
      img.src = item.image;
      img.alt = item.token;
      const label = document.createElement("strong");
      label.innerText = item.token;
      card.appendChild(img);
      card.appendChild(label);
      card.onclick = () => {
        elements.textInput.value = item.token;
        convertTextToSign();
      };
      elements.library.appendChild(card);
    });
}

async function loadLibrary() {
  const payload = await request("/library", { method: "GET", headers: {} });
  state.libraryItems = payload.items || [];
  renderLibrary();
}

elements.startCamera.onclick = startCamera;
elements.convertBtn.onclick = convertTextToSign;
elements.speakBtn.onclick = speakPhrase;
elements.librarySearch.oninput = (event) => renderLibrary(event.target.value);

loadLibrary();
