import { estimate, outcomes, validateModel } from "./lr.mjs";

const byId = id => document.getElementById(id);
const form = byId("calculator");
const read = byId("ocr-read");
const candidate = byId("candidate");
const lighting = byId("lighting");
const blur = byId("blur");
const file = byId("model-file");
const reset = byId("reset-model");
const result = byId("result");
const number = new Intl.NumberFormat("en", { maximumSignificantDigits: 3 });
const percent = new Intl.NumberFormat("en", { style: "percent", maximumSignificantDigits: 3 });
let demoModel;
let currentModel;
let selectionRequest = 0;

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function showMessage(id, message) {
  const node = byId(id);
  node.textContent = message;
  node.hidden = !message;
}

function setOptions(select, values, preferred) {
  select.replaceChildren(...values.map(value => {
    const option = element("option", value.replace(/[_-]/g, " ").replace(/^./, c => c.toUpperCase()));
    option.value = value;
    return option;
  }));
  if (values.includes(preferred)) select.value = preferred;
}

function updateBlur(preferred) {
  const values = Object.keys(currentModel.conditions).map(key => key.split("/"))
    .filter(([light]) => light === lighting.value).map(([, blurLabel]) => blurLabel);
  setOptions(blur, values, preferred);
}

function useModel(model, isDemo) {
  currentModel = model;
  byId("model-name").textContent = isDemo ? "Synthetic demo" : "Fitted model";
  byId("model-note").textContent = isDemo ? "Built from simulated plate reads." : model.reader + " · " + model.population;
  reset.hidden = isDemo || !demoModel;
  const lights = [...new Set(Object.keys(model.conditions).map(key => key.split("/")[0]))];
  setOptions(lighting, lights, isDemo ? "dim" : lighting.value);
  updateBlur(isDemo ? "blurry" : blur.value);
  for (const control of [lighting, blur, byId("calculate")]) control.disabled = false;
  showMessage("model-error", "");
  showMessage("input-error", "");
  if (isDemo) {
    read.value = candidate.value = "T1234A";
    renderEstimate();
  } else {
    read.value = candidate.value = "";
    result.replaceChildren(element("p", "Enter a plate comparison to calculate an LR."));
  }
}

function renderEstimate() {
  const comparison = estimate(currentModel, read.value, candidate.value, lighting.value + "/" + blur.value);
  const label = element("p", outcomes[comparison.event], "result-outcome");
  if (comparison.reason) {
    result.replaceChildren(element("p", "No estimate available", "result-outcome"),
      element("p", comparison.reason), label);
  } else {
    const { lr } = comparison;
    const interpretation = lr === 1
      ? "This outcome was estimated to be equally likely under both hypotheses."
      : "This outcome was estimated to be " + number.format(lr > 1 ? lr : 1 / lr) +
        " times as likely if the image shows " + (lr > 1 ? "the candidate plate." : "a different plate.");
    const bars = element("div", undefined, "bars");
    ["Same plate", "Different plate"].forEach((name, index) => {
      const probability = comparison.probabilities[index];
      const bar = element("div");
      const barLabel = element("div", undefined, "bar-label");
      barLabel.append(element("span", name), element("span", percent.format(probability)));
      const meter = element("meter");
      meter.value = probability;
      meter.setAttribute("aria-label", name + " estimated outcome probability");
      bar.append(barLabel, meter);
      bars.append(bar);
    });
    result.replaceChildren(element("p", number.format(lr), "result-value"), label,
      element("p", interpretation), bars);
  }
  if (comparison.hits) {
    const counts = comparison.hits.map((hit, i) => hit + "/" + comparison.totals[i]);
    result.append(element("p", "Training counts · Same plate " + counts[0] +
      " · Different plate " + counts[1], "small counts"));
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  try {
    renderEstimate();
    showMessage("input-error", "");
  } catch (error) {
    showMessage("input-error", error.message);
    result.replaceChildren(element("p", "Check the plate text and try again."));
  }
});

function conditionsChanged() {
  if (candidate.value.trim()) form.requestSubmit();
}

lighting.addEventListener("change", () => {
  updateBlur(blur.value);
  conditionsChanged();
});
blur.addEventListener("change", conditionsChanged);
file.addEventListener("change", async () => {
  const selected = file.files[0];
  const request = ++selectionRequest;
  file.value = "";
  if (!selected) return;
  try {
    if (selected.size > 5_000_000) throw new Error("Choose a fitted JSON file under 5 MB.");
    const model = validateModel(JSON.parse(await selected.text()));
    if (request === selectionRequest) useModel(model, false);
  } catch (error) {
    if (request === selectionRequest) showMessage("model-error",
      error instanceof SyntaxError ? "That file is not valid JSON." : error.message);
  }
});
reset.addEventListener("click", () => {
  ++selectionRequest;
  useModel(demoModel, true);
});

try {
  const response = await fetch("./demo-model.json");
  if (!response.ok) throw new Error("Demo response failed.");
  demoModel = validateModel(await response.json());
  if (!currentModel) useModel(demoModel, true);
  else reset.hidden = false;
} catch {
  if (!currentModel) result.replaceChildren(element("p", "The demo could not load. Load a fitted model to start."));
}
