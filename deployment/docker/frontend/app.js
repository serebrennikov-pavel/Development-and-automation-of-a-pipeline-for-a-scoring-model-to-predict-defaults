// Клиентская логика формы скоринга и отображения ответа API.
const examplePayload = {
  LIMIT_BAL: 200000, SEX: 2, EDUCATION: 2, MARRIAGE: 1, AGE: 34,
  PAY_0: 0, PAY_2: 0, PAY_3: 0, PAY_4: 0, PAY_5: 0, PAY_6: 0,
  BILL_AMT1: 50000, BILL_AMT2: 48000, BILL_AMT3: 47000,
  BILL_AMT4: 46000, BILL_AMT5: 45000, BILL_AMT6: 44000,
  PAY_AMT1: 5000, PAY_AMT2: 5000, PAY_AMT3: 4000,
  PAY_AMT4: 4000, PAY_AMT5: 4500, PAY_AMT6: 4500,
};

const form = document.getElementById("score-form");
const resultCard = document.getElementById("result-card");
const probabilityEl = document.getElementById("result-probability");
const decisionEl = document.getElementById("result-decision");
const metaEl = document.getElementById("result-meta");
const modelInfoEl = document.getElementById("model-info");

function collectPayload() {
  const payload = {};
  for (const input of form.querySelectorAll("input[name]")) {
    payload[input.name] = Number(input.value);
  }
  return payload;
}

function fillExample() {
  for (const [name, value] of Object.entries(examplePayload)) {
    const input = form.querySelector("input[name=" + name + "]");
    if (input) {
      input.value = value;
    }
  }
}

async function loadModelInfo() {
  try {
    const response = await fetch("/api/model-info");
    if (!response.ok) {
      throw new Error("HTTP " + response.status);
    }
    const info = await response.json();
    const primary = info.primary || {};
    modelInfoEl.textContent =
      "Модель: " + (primary.version || "unknown") +
      " | бэкенд: " + (primary.backend || "unknown") +
      " | A/B включён: " + (info.ab_enabled ? "да" : "нет");
  } catch (error) {
    modelInfoEl.textContent = "Не удалось получить сведения о модели: " + error.message;
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = collectPayload();
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      const text = await response.text();
      throw new Error("HTTP " + response.status + ": " + text);
    }
    const result = await response.json();
    resultCard.hidden = false;
    resultCard.classList.toggle("high-risk", result.default_prediction === 1);
    probabilityEl.textContent = "Вероятность дефолта: " + (result.default_probability * 100).toFixed(2) + "%";
    decisionEl.textContent = result.default_prediction === 1
      ? "Решение: ожидается дефолт"
      : "Решение: дефолт не ожидается";
    metaEl.textContent = "Версия модели: " + result.model_version + ", вариант: " + result.variant;
  } catch (error) {
    resultCard.hidden = false;
    resultCard.classList.remove("high-risk");
    probabilityEl.textContent = "Ошибка запроса: " + error.message;
    decisionEl.textContent = "";
    metaEl.textContent = "";
  }
});

document.getElementById("fill-example").addEventListener("click", fillExample);
fillExample();
loadModelInfo();
