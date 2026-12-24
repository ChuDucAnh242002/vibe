"use strict";

const form = document.querySelector("#form");
const input = document.querySelector("#message");
const messages = document.querySelector("#messages");
const status = document.querySelector("#status");
const mic = document.querySelector("#mic");
const send = document.querySelector("#send");
const clear = document.querySelector("#clear");
let history = [];
let busy = false;
let recorder = null;
let stream = null;
let recordingTimer = null;
let activeAudio = null;
let generationProvider = null;

function updateModeDescription() {
  const mode = document.querySelector('input[name="mode"]:checked').value;
  document.querySelector("#vehicle-source-container").hidden = mode !== "intent";
  document.querySelector("#mode-description").textContent = mode === "qa"
    ? "Q&A · Local question-pair lookup"
    : mode === "intent"
      ? "Vehicle intents · Finnish examples only: Mitsubishi OGGL18E2 (2018) and an old Fordson manual"
      : generationProvider === "gateway"
        ? "Generative · Prompts, history and retrieved context are sent to the cloud"
        : "Generative · Local language model";
}

async function loadConfiguration() {
  try {
    const response = await fetch("api/config");
    if (!response.ok) throw new Error("Unable to load generation settings.");
    const config = await response.json();
    if (!["local", "gateway"].includes(config.generation_provider)) {
      throw new Error("Invalid generation settings.");
    }
    generationProvider = config.generation_provider;
    document.querySelector("#provider-badge").textContent =
      generationProvider === "gateway" ? "CLOUD GENERATION" : "LOCAL MODELS";
    updateModeDescription();
    setBusy(false);
  } catch (error) {
    status.textContent = error.message;
    document.querySelector("#provider-badge").textContent = "UNAVAILABLE";
  }
}

function setBusy(value) {
  busy = value;
  send.disabled = value || generationProvider === null;
  mic.disabled = value;
  clear.disabled = value;
  document.querySelectorAll('input[name="mode"]').forEach((el) => { el.disabled = value; });
}

function setRecording(value) {
  send.disabled = value || generationProvider === null;
  clear.disabled = value;
  document.querySelectorAll('input[name="mode"]').forEach((el) => { el.disabled = value; });
}

function showMessage(role, text) {
  document.querySelector("#welcome")?.remove();
  const row = document.createElement("div");
  row.className = `message ${role}`;
  const label = document.createElement("span");
  label.className = "message-label";
  label.textContent = role === "user" ? "You" : "Vibe";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  row.append(label, bubble);
  if (role === "assistant") {
    const listen = document.createElement("button");
    listen.type = "button";
    listen.className = "listen";
    listen.textContent = "▶ Listen";
    listen.addEventListener("click", () => speak(text));
    row.append(listen);
  }
  messages.append(row);
  messages.scrollTop = messages.scrollHeight;
}

async function request(path, body, contentType) {
  const response = await fetch(path, { method: "POST", headers: { "Content-Type": contentType }, body });
  if (!response.ok) {
    if (response.headers.get("content-type")?.includes("application/json")) {
      const error = await response.json();
      throw new Error(error.error || `Request failed (${response.status}).`);
    }
    throw new Error(`Request failed (${response.status}).`);
  }
  return response;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text || busy || generationProvider === null || (recorder && recorder.state === "recording")) return;
  const mode = document.querySelector('input[name="mode"]:checked').value;
  const vehicleSource = document.querySelector("#vehicle-source").value;
  if (mode === "intent" && !vehicleSource) {
    status.textContent = "Choose an example vehicle manual first.";
    return;
  }
  showMessage("user", text);
  input.value = "";
  status.textContent = "Thinking…";
  setBusy(true);
  try {
    const response = await request("api/chat", JSON.stringify({ mode, message: text, history: history.slice(-10), vehicle_source: mode === "intent" ? vehicleSource : null }), "application/json");
    const { answer } = await response.json();
    showMessage("assistant", answer);
    history.push({ role: "user", content: text }, { role: "assistant", content: answer });
    status.textContent = "";
  } catch (error) {
    status.textContent = error.message;
    input.value = text;
  } finally { setBusy(false); input.focus(); }
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

clear.addEventListener("click", () => {
  history = [];
  messages.replaceChildren();
  status.textContent = "New conversation started.";
  input.focus();
});

document.querySelectorAll('input[name="mode"]').forEach((radio) => {
  radio.addEventListener("change", updateModeDescription);
});

loadConfiguration();

async function speak(text) {
  status.textContent = "Preparing audio…";
  try {
    const response = await request("api/speech", JSON.stringify({ text }), "application/json");
    const url = URL.createObjectURL(await response.blob());
    if (activeAudio) { activeAudio.pause(); URL.revokeObjectURL(activeAudio.src); }
    activeAudio = new Audio(url);
    activeAudio.onended = () => URL.revokeObjectURL(url);
    activeAudio.onerror = () => { URL.revokeObjectURL(url); status.textContent = "Audio playback failed."; };
    await activeAudio.play();
    status.textContent = "";
  } catch (error) { status.textContent = error.message; }
}

function wav(samples) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const write = (offset, text) => { for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i)); };
  write(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); write(8, "WAVE");
  write(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, 16000, true);
  view.setUint32(28, 32000, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  write(36, "data"); view.setUint32(40, samples.length * 2, true);
  samples.forEach((value, i) => { const n = Math.max(-1, Math.min(1, value)); view.setInt16(44 + i * 2, n < 0 ? n * 32768 : n * 32767, true); });
  return buffer;
}

mic.addEventListener("click", async () => {
  if (recorder && recorder.state === "recording") { recorder.stop(); return; }
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    status.textContent = "Microphone recording requires a supported browser and HTTPS or localhost.";
    return;
  }
  setBusy(true);
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const chunks = [];
    recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
    recorder.onerror = () => { status.textContent = "Recording failed."; };
    recorder.onstop = async () => {
      clearTimeout(recordingTimer);
      stream.getTracks().forEach((track) => track.stop());
      mic.classList.remove("recording");
      mic.setAttribute("aria-label", "Start recording");
      setRecording(false);
      setBusy(true);
      status.textContent = "Transcribing…";
      let context;
      try {
        context = new AudioContext();
        const decoded = await context.decodeAudioData(await new Blob(chunks).arrayBuffer());
        const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * 16000), 16000);
        const source = offline.createBufferSource();
        source.buffer = decoded;
        source.connect(offline.destination);
        source.start();
        const audio = await offline.startRendering();
        const response = await request("api/transcribe", wav(audio.getChannelData(0)), "audio/wav");
        const result = await response.json();
        input.value = [input.value.trim(), result.text.trim()].filter(Boolean).join(" ");
        status.textContent = result.text.trim() ? "" : "No speech was recognized.";
      } catch (error) { status.textContent = error.message; }
      finally { if (context) await context.close(); setBusy(false); input.focus(); }
    };
    recorder.start();
    setBusy(false);
    setRecording(true);
    mic.classList.add("recording");
    mic.setAttribute("aria-label", "Stop recording");
    status.textContent = "Recording… select the microphone again to stop (30 second limit).";
    recordingTimer = setTimeout(() => { if (recorder.state === "recording") recorder.stop(); }, 29000);
  } catch (error) {
    if (stream) stream.getTracks().forEach((track) => track.stop());
    setBusy(false);
    status.textContent = `Microphone unavailable: ${error.message}`;
  }
});
