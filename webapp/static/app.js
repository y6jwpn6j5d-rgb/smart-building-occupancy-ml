// Occupancy Detector page: sends the four readings to /api/predict (the saved Python model)
// and draws the answer. No prediction is calculated in JavaScript.

const NAMES = ["temperature", "humidity", "light", "co2"];
let waiting = null;          // timer, so we ask the server at most every 120 ms while a slider moves

// ---------------------------------------------------------------- read and set the four readings
function readings() {
  const values = {};
  for (const name of NAMES) {
    values[name] = parseFloat(document.getElementById(name).value);
  }
  return values;
}

function setReadings(list) {
  NAMES.forEach(function (name, index) {
    document.getElementById(name).value = list[index];
    document.getElementById(name + "-range").value = list[index];
  });
  askModel();
}

// keep each slider and its number box in step
for (const name of NAMES) {
  const box = document.getElementById(name);
  const slider = document.getElementById(name + "-range");
  slider.addEventListener("input", function () { box.value = slider.value; askSoon(); });
  box.addEventListener("input", function () { slider.value = box.value; askSoon(); });
}

function askSoon() {
  clearTimeout(waiting);
  waiting = setTimeout(askModel, 120);
}

// ---------------------------------------------------------------- ask the server
async function askModel() {
  const values = readings();
  const response = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(values),
  });
  const answer = await response.json();
  const error = document.getElementById("error");
  if (!response.ok) {
    error.textContent = answer.error;
    error.hidden = false;
    return;
  }
  error.hidden = true;
  showAnswer(answer, values);
}

// ---------------------------------------------------------------- draw the answer
function showAnswer(answer, values) {
  const percent = answer.probability * 100;

  // gauge
  document.getElementById("gauge-fill").setAttribute("stroke-dasharray", percent.toFixed(1) + " 100");
  document.getElementById("gauge-number").textContent = percent.toFixed(1) + "%";

  // verdict
  const verdict = document.getElementById("verdict");
  verdict.textContent = answer.label.toUpperCase();
  verdict.className = "verdict-text " + (answer.occupied ? "is-occupied" : "is-empty");
  const sure = Math.abs(percent - 50) > 35 ? "confident" : (Math.abs(percent - 50) > 15 ? "fairly sure" : "uncertain");
  document.getElementById("verdict-sub").textContent = "The model is " + sure + " (threshold " + answer.threshold * 100 + "%).";
  document.getElementById("result").className = "panel result " + (answer.occupied ? "glow-occupied" : "glow-empty");

  drawRoom(values, answer.probability);
  if (answer.explanation) {
    drawWhy(answer.explanation);
  } else {
    document.getElementById("why").hidden = true;
  }
}

// the room drawing: lamp glow follows light, dots follow CO2, the person follows the model's probability
function drawRoom(values, probability) {
  const glow = Math.min(values.light / 600, 1);
  document.getElementById("room-light").setAttribute("opacity", (0.08 + 0.85 * glow).toFixed(2));
  document.getElementById("room-person").setAttribute("opacity", (0.08 + 0.92 * probability).toFixed(2));

  const group = document.getElementById("room-co2");
  group.innerHTML = "";
  const dots = Math.max(0, Math.min(40, Math.round((values.co2 - 400) / 40)));
  for (let i = 0; i < dots; i++) {
    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    // fixed pseudo-random positions, so the dots do not jump while a slider moves
    dot.setAttribute("cx", 30 + ((i * 73) % 260));
    dot.setAttribute("cy", 30 + ((i * 41) % 130));
    dot.setAttribute("r", 2.2);
    dot.setAttribute("class", "co2-dot");
    group.appendChild(dot);
  }
}

// the "why" chart: one bar per sensor, left = towards empty, right = towards occupied
function drawWhy(explanation) {
  const container = document.getElementById("why-bars");
  container.innerHTML = "";
  const rows = [{ label: "Starting point (intercept)", contribution: explanation.intercept, base: true }].concat(explanation.parts);
  let largest = 1;
  for (const row of rows) { largest = Math.max(largest, Math.abs(row.contribution)); }

  for (const row of rows) {
    const width = (Math.abs(row.contribution) / largest) * 50;
    const line = document.createElement("div");
    line.className = "why-row" + (row.base ? " is-base" : "");
    const towards = row.contribution >= 0 ? "occupied" : "empty";
    line.innerHTML =
      '<span class="why-label"></span>' +
      '<span class="why-track"><span class="why-mid"></span>' +
      '<span class="why-fill ' + (row.contribution >= 0 ? "to-occ" : "to-empty") + '" style="' +
      (row.contribution >= 0 ? "left:50%;" : "right:50%;") + "width:" + width.toFixed(1) + '%"></span></span>' +
      '<span class="why-value"></span>';
    line.querySelector(".why-label").textContent = row.label;
    line.querySelector(".why-value").textContent = (row.contribution >= 0 ? "+" : "") + row.contribution.toFixed(2);
    line.dataset.tip = row.label + ": " + (row.contribution >= 0 ? "+" : "") + row.contribution.toFixed(3) + " towards " + towards;
    container.appendChild(line);
  }

  // one sentence about the strongest sensor
  const parts = explanation.parts.slice().sort(function (a, b) { return Math.abs(b.contribution) - Math.abs(a.contribution); });
  const top = parts[0];
  document.getElementById("why-sentence").textContent =
    top.label + " has the biggest say here: it pushes " + (top.contribution >= 0 ? "towards occupied" : "towards empty") +
    " by " + Math.abs(top.contribution).toFixed(2) + " points. Total score " + explanation.score.toFixed(2) +
    (explanation.score >= 0 ? " (above 0, so occupied)." : " (below 0, so empty).");

  // the calculation
  document.getElementById("math-score").textContent = explanation.score.toFixed(3);
  document.getElementById("math-prob").textContent = (explanation.probability_check * 100).toFixed(1) + "%";
  let table = "<tr><th>Sensor</th><th>Coefficient</th><th>Scaled value</th><th>Push</th></tr>";
  for (const part of explanation.parts) {
    table += "<tr><td>" + part.label + "</td><td>" + part.coefficient.toFixed(3) + "</td><td>" +
             part.scaled.toFixed(3) + "</td><td>" + part.contribution.toFixed(3) + "</td></tr>";
  }
  table += "<tr><td>Intercept</td><td></td><td></td><td>" + explanation.intercept.toFixed(3) + "</td></tr>";
  document.getElementById("math-table").innerHTML = table;
}

// ---------------------------------------------------------------- presets and real moments
for (const chip of document.querySelectorAll("[data-preset]")) {
  chip.addEventListener("click", function () { setReadings(chip.dataset.preset.split(",")); });
}

for (const button of document.querySelectorAll(".ask")) {
  button.addEventListener("click", function () {
    const card = document.getElementById(button.dataset.card);
    card.querySelector(".card-answer").hidden = false;
    card.classList.add("revealed");
    setReadings(button.dataset.example.split(","));
    document.getElementById("detector").scrollIntoView({ behavior: "smooth" });
  });
}

document.getElementById("reveal-all").addEventListener("click", function () {
  for (const card of document.querySelectorAll(".card")) {
    card.querySelector(".card-answer").hidden = false;
    card.classList.add("revealed");
  }
  document.getElementById("scoreboard").hidden = false;
});

// ---------------------------------------------------------------- tooltips for every element with data-tip
const tooltip = document.getElementById("tooltip");
document.addEventListener("mousemove", function (event) {
  const target = event.target.closest("[data-tip]");
  if (!target) { tooltip.hidden = true; return; }
  tooltip.textContent = target.dataset.tip;
  tooltip.hidden = false;
  tooltip.style.left = event.clientX + 14 + "px";
  tooltip.style.top = event.clientY + 14 + "px";
});

askModel();   // first answer when the page opens
