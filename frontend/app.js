const parameterNames = ["Lgate", "Tox", "Ndrift", "Lfox", "Tfox"];
const parameterLabels = {
  Lgate: "Lgate（栅长）",
  Tox: "Tox（栅氧厚度）",
  Ndrift: "Ndrift（漂移区掺杂浓度）",
  Lfox: "Lfox（场氧长度）",
  Tfox: "Tfox（场氧厚度）",
};

const defaultRanges = {
  Lgate: [0.8, 1.0],
  Tox: [0.03, 0.07],
  Ndrift: [9e15, 1.1e16],
  Lfox: [1.0, 3.5],
  Tfox: [0.2, 0.8],
};

const predictionMetric = "击穿电压退化率";

function createParameterRangeInputs() {
  const container = document.getElementById("parameter-ranges");
  container.innerHTML = "";

  parameterNames.forEach((name) => {
    const item = document.createElement("div");
    item.className = "range-item";

    const title = document.createElement("div");
    title.className = "range-name";
    title.textContent = parameterLabels[name];

    const pair = document.createElement("div");
    pair.className = "pair";

    const minInput = document.createElement("input");
    minInput.type = "number";
    minInput.step = "any";
    minInput.name = `parameter-ranges.${name}.min`;
    minInput.placeholder = "最小值";
    minInput.value = defaultRanges[name][0];

    const maxInput = document.createElement("input");
    maxInput.type = "number";
    maxInput.step = "any";
    maxInput.name = `parameter-ranges.${name}.max`;
    maxInput.placeholder = "最大值";
    maxInput.value = defaultRanges[name][1];

    pair.append(minInput, maxInput);
    item.append(title, pair);
    container.append(item);
  });
}

createParameterRangeInputs();

const form = document.getElementById("optimize-form");
const runButton = document.getElementById("run-button");
const modal = document.getElementById("result-modal");
const modalBody = document.getElementById("modal-body");
const historyList = document.getElementById("history-list");
const historyStorageKey = "ldmos-optimization-history";

renderHistory();

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  runButton.disabled = true;
  runButton.textContent = "运行中...";

  try {
    const payload = buildPayload(new FormData(form));
    const response = await fetch("/api/optimize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "运行失败");
    }

    saveHistory(data.results);
    showResults(data.results);
  } catch (error) {
    showError(error.message);
  } finally {
    runButton.disabled = false;
    runButton.textContent = "开始运行";
  }
});

modal.addEventListener("click", (event) => {
  if (event.target.matches("[data-close-modal]")) {
    closeModal();
  }
});

historyList.addEventListener("click", (event) => {
  const item = event.target.closest(".history-item");
  if (!item) {
    return;
  }

  const history = readHistory();
  const record = history[Number(item.dataset.index)];
  if (record) {
    showResults(record.results, `历史记录：${record.timeText}`);
  }
});

function buildPayload(formData) {
  return {
    objectiveMetric: predictionMetric,
    objectiveDirection: "min",
    ranges: collectRanges(formData),
    constraints: {},
    populationSize: formData.get("populationSize"),
    generations: formData.get("generations"),
    crossoverRate: formData.get("crossoverRate"),
    mutationRate: formData.get("mutationRate"),
    topK: formData.get("topK"),
  };
}

function collectRanges(formData) {
  return Object.fromEntries(
    parameterNames.map((name) => [
      name,
      {
        min: formData.get(`parameter-ranges.${name}.min`),
        max: formData.get(`parameter-ranges.${name}.max`),
      },
    ]),
  );
}

function showResults(results, title = "运行结果") {
  if (!results.length) {
    showError("没有得到满足条件的结果。");
    return;
  }

  document.getElementById("modal-title").textContent = title;
  modalBody.innerHTML = `
    <div class="result-list">
      ${results.map(renderResult).join("")}
    </div>
  `;
  openModal();
}

function renderResult(result, index) {
  const params = Object.entries(result.params)
    .map(([key, value]) => `<span>${parameterLabels[key] || key}: ${value}</span>`)
    .join("");
  const predictionValue = result.prediction[predictionMetric];

  return `
    <article class="result-item">
      <h3>第 ${index + 1} 组参数</h3>
      <div class="result-grid">${params}</div>
      <div class="result-grid">
        <span>${predictionMetric}: ${predictionValue}</span>
        <span>ratio优化策略: ${result.objectiveDirection === "min" ? "最小化" : "最大化"}</span>
      </div>
    </article>
  `;
}

function showError(message) {
  document.getElementById("modal-title").textContent = "运行结果";
  modalBody.innerHTML = `<p class="error-text">错误：${message}</p>`;
  openModal();
}

function openModal() {
  modal.hidden = false;
}

function closeModal() {
  modal.hidden = true;
}

function saveHistory(results) {
  const now = new Date();
  const history = readHistory();
  const bestResult = results[0];
  const record = {
    id: now.getTime(),
    runNumber: (history[0]?.runNumber || 0) + 1,
    timeText: formatTime(now),
    results,
    bestValue: bestResult?.prediction?.[predictionMetric] ?? null,
  };

  localStorage.setItem(historyStorageKey, JSON.stringify([record, ...history].slice(0, 5)));
  renderHistory();
}

function readHistory() {
  try {
    const parsed = JSON.parse(localStorage.getItem(historyStorageKey) || "[]");
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function renderHistory() {
  const history = readHistory();

  if (!history.length) {
    historyList.innerHTML = `<div class="history-empty">暂无运行记录</div>`;
    return;
  }

  historyList.innerHTML = history
    .map((record, index) => {
      const bestValue = record.bestValue === null || record.bestValue === undefined
        ? "-"
        : Number(record.bestValue).toFixed(6);
      const count = Array.isArray(record.results) ? record.results.length : 0;

      return `
        <button class="history-item" type="button" data-index="${index}">
          <span class="history-run">第 ${record.runNumber || history.length - index} 次运行</span>
          <span class="history-time">${record.timeText}</span>
          <span class="history-meta">最优退化率 ${bestValue} · ${count} 组结果</span>
        </button>
      `;
    })
    .join("");
}

function formatTime(date) {
  const pad = (value) => String(value).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

