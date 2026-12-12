// Front end for app/server.py. No build step: plain DOM code.
const $ = (id) => document.getElementById(id);

const state = {
  classes: [],      // [{id, code, name}]
  models: [],       // from /api/info
  file: null,       // the uploaded image
  target: null,     // class the heatmap explains; null = predicted class
  request: 0,       // newest request id, so late responses are ignored
  objectUrl: null,
};

const SAFE_CLASS = 0;

// ---------------------------------------------------------------- startup

async function init() {
  let info;
  try {
    const response = await fetch("/api/info");
    info = await response.json();
  } catch (error) {
    toast("Cannot reach the server. Is app/server.py running?");
    return;
  }
  state.classes = info.classes;
  state.models = info.models;

  if (!state.models.length) {
    document.querySelector(".layout").hidden = true;
    $("ckpt-dir").textContent = info.checkpoint_dir;
    $("no-models").hidden = false;
    $("model-select").innerHTML = "<option>No models</option>";
    return;
  }

  const select = $("model-select");
  select.innerHTML = "";
  for (const model of state.models) {
    const option = document.createElement("option");
    option.value = model.tag;
    const acc = model.test_accuracy != null ? ` · ${pct(model.test_accuracy, 1)} test` : "";
    option.textContent = `${model.name}${model.split ? ` (${model.split})` : ""}${acc}`;
    select.append(option);
  }
  select.disabled = false;
  select.addEventListener("change", () => {
    showModelCard();
    if (state.file) run();
  });
  showModelCard();
}

// ---------------------------------------------------------------- image input

function bindInput() {
  const dropzone = $("dropzone");
  const input = $("file-input");

  input.addEventListener("change", () => input.files[0] && setFile(input.files[0]));
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") { event.preventDefault(); input.click(); }
  });
  ["dragenter", "dragover"].forEach((name) => dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    dropzone.classList.add("drag");
  }));
  ["dragleave", "drop"].forEach((name) => dropzone.addEventListener(name, () => dropzone.classList.remove("drag")));
  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    const file = [...event.dataTransfer.files].find((f) => f.type.startsWith("image/"));
    file ? setFile(file) : toast("Drop an image file (JPG or PNG).");
  });
  // Dropping outside the zone should not navigate away from the page.
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());

  document.addEventListener("paste", (event) => {
    const item = [...(event.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) setFile(item.getAsFile());
  });

  $("replace-btn").addEventListener("click", () => { input.value = ""; input.click(); });
}

function setFile(file) {
  if (!state.models.length) return;
  if (!file.type.startsWith("image/")) { toast("That file is not an image."); return; }
  if (file.size > 15 * 1024 * 1024) { toast("The image is larger than 15 MB."); return; }
  state.file = file;
  state.target = null;
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = URL.createObjectURL(file);
  $("original-img").src = state.objectUrl;
  $("heatmap-img").removeAttribute("src");
  $("dropzone").hidden = true;
  $("stage").hidden = false;
  $("view-controls").hidden = false;
  run();
}

// ---------------------------------------------------------------- prediction

async function run() {
  const id = ++state.request;
  const body = new FormData();
  body.append("image", state.file);
  body.append("model", $("model-select").value);
  if (state.target != null) body.append("target", state.target);

  $("busy").hidden = false;
  try {
    const response = await fetch("/api/predict", { method: "POST", body });
    const data = await response.json();
    if (id !== state.request) return;  // a newer request has started
    if (!response.ok) throw new Error(data.detail || `Server error ${response.status}`);
    render(data);
  } catch (error) {
    if (id === state.request) toast(error.message || "Prediction failed.");
  } finally {
    if (id === state.request) $("busy").hidden = true;
  }
}

function render(data) {
  $("heatmap-img").src = data.heatmap;

  // Verdict
  const predicted = state.classes[data.predicted];
  const confidence = data.probabilities[data.predicted];
  const safe = data.predicted === SAFE_CLASS;
  $("verdict-placeholder").hidden = true;
  $("verdict").hidden = false;
  const pill = $("status-pill");
  pill.textContent = safe ? "Attentive" : "Distracted";
  pill.className = `status-pill ${safe ? "safe" : "danger"}`;
  const ring = $("ring");
  ring.className = `ring ${safe ? "safe" : "danger"}`;
  ring.style.setProperty("--p", (confidence * 100).toFixed(1));
  $("ring-value").textContent = pct(confidence, 1);
  $("verdict-code").textContent = `${predicted.code} · predicted class`;
  $("verdict-name").textContent = predicted.name[0].toUpperCase() + predicted.name.slice(1);
  const runnerUp = state.classes[data.ranking[1]];
  $("verdict-sub").textContent =
    `${confidenceWord(confidence)} on this image. Next most likely: ${runnerUp.name}, at ${pct(data.probabilities[data.ranking[1]], 1)}.`;

  // Bars, most likely first
  const list = $("bars");
  list.innerHTML = "";
  for (const index of data.ranking) {
    const cls = state.classes[index];
    const li = document.createElement("li");
    if (index === data.predicted) li.className = "top";
    li.innerHTML = `
      <button type="button" aria-pressed="${index === data.target}" title="Show the Grad-CAM for ${cls.name}">
        <span class="code">${cls.code}</span>
        <span class="name">${cls.name}</span>
        <span class="pct">${pct(data.probabilities[index], 1)}</span>
        <span class="track"><span class="fill"></span></span>
      </button>`;
    li.querySelector("button").addEventListener("click", () => {
      state.target = index === data.predicted ? null : index;
      run();
    });
    list.append(li);
    requestAnimationFrame(() => {
      li.querySelector(".fill").style.width = `${Math.max(data.probabilities[index] * 100, 0.4)}%`;
    });
  }
  $("classes-card").hidden = false;

  // Caption
  const target = state.classes[data.target];
  $("explaining").innerHTML = data.target === data.predicted
    ? `Heatmap explains the prediction <b>${target.code} ${target.name}</b>. Red regions raised that score most. Computed in ${data.elapsed_ms} ms.`
    : `Heatmap explains <b>${target.code} ${target.name}</b>, a class the model gives ${pct(data.probabilities[data.target], 1)}, instead of the top prediction. Click the top class to go back.`;
}

// ---------------------------------------------------------------- view controls

function bindView() {
  const stage = $("stage");
  stage.dataset.view = "overlay";
  document.querySelectorAll(".segmented button").forEach((button) => {
    button.addEventListener("click", () => {
      stage.dataset.view = button.dataset.view;
      document.querySelectorAll(".segmented button").forEach((b) =>
        b.setAttribute("aria-checked", String(b === button)));
    });
  });
  const slider = $("opacity");
  slider.addEventListener("input", () => {
    $("heatmap-img").style.opacity = slider.value / 100;
    $("opacity-value").textContent = `${slider.value}%`;
  });
}

function showModelCard() {
  const model = state.models.find((m) => m.tag === $("model-select").value);
  if (!model) return;
  const stats = [
    [model.split === "driver-wise split" ? "Accuracy, unseen drivers" : "Test accuracy (seen drivers)", model.test_accuracy != null ? pct(model.test_accuracy, 1) : "n/a"],
    ["Macro-F1", model.macro_f1 != null ? model.macro_f1.toFixed(3) : "n/a"],
    ["Split", model.split ? model.split.replace(" split", "") : "n/a"],
  ];
  $("model-stats").innerHTML = stats.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
  $("model-card").hidden = false;
}

// ---------------------------------------------------------------- helpers

function pct(value, digits = 0) {
  return `${(value * 100).toFixed(digits)}%`;
}

function confidenceWord(p) {
  if (p >= 0.9) return "High confidence";
  if (p >= 0.6) return "Moderate confidence";
  return "Low confidence: the model is unsure";
}

let toastTimer;
function toast(message) {
  const el = $("toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4500);
}

bindInput();
bindView();
init();
