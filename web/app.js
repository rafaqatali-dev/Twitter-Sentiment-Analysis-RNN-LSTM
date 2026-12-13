"use strict";
/* Twitter Sentiment Analysis — in-browser LSTM inference (ONNX Runtime Web).
   Preprocessing mirrors src/preprocessing.py exactly:
   lowercase -> remove URLs & @mentions -> '#' to space -> strip non a-z ->
   tokenise -> vocab lookup (<unk>=1) -> truncate to 40 tokens.
   The model receives the unpadded sequence, which gives identical results
   to the packed training-time model (verified: 300/300 agreement). */

const LABELS = ["negative", "neutral", "positive"];
const MAX_LEN = 40;
const EXAMPLES = [
  "@SouthwestAir just had a great flight #4223 with Damion! He was the best #damionflight4223",
  "@united Thank you for the amazing flight and friendly crew today!",
  "@AmericanAir Do you happen to know if that plane will be repainted, or fly \"off into the sunset?\"",
  "@united what a joke. Hang up on customers!!",
  "@SouthwestAir my flight was delayed 4 hours and nobody helped us. Worst experience ever."
];
/* Expected sentiment of each example (for the coloured dot on its card). */
const EXAMPLE_DOTS = ["🟢", "🟢", "🟡", "🔴", "🔴"];
const LABEL_STYLE = {
  negative: ["🔴", "#fb4d6d"],
  neutral: ["🟡", "#fbbf24"],
  positive: ["🟢", "#34d399"]
};

function cleanText(text) {
  return String(text)
    .toLowerCase()
    .replace(/https?:\/\/\S+|www\.\S+/g, " ")
    .replace(/@\w+/g, " ")
    .replace(/#/g, " ")
    .replace(/[^a-z\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function tokenize(text) {
  const cleaned = cleanText(text);
  return cleaned ? cleaned.split(" ") : [];
}

function encode(text, wordToIdx) {
  return tokenize(text)
    .slice(0, MAX_LEN)
    .map((tok) => (Object.prototype.hasOwnProperty.call(wordToIdx, tok) ? wordToIdx[tok] : 1));
}

function softmax(logits) {
  const max = Math.max.apply(null, logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { cleanText, tokenize, encode, softmax, EXAMPLES, LABELS };
}

if (typeof document !== "undefined") {
  const statusEl = document.getElementById("modelStatus");
  const inputEl = document.getElementById("tweetInput");
  const btnEl = document.getElementById("analyzeBtn");
  const chipsEl = document.getElementById("exampleChips");
  const charCountEl = document.getElementById("charCount");
  const historyBox = document.getElementById("historyBox");
  const historyList = document.getElementById("historyList");
  let session = null;
  let wordToIdx = null;
  const history = [];

  /* ----- example tweet cards ----- */
  EXAMPLES.forEach((example, i) => {
    const card = document.createElement("button");
    card.className = "example-card";
    card.type = "button";
    card.title = "Click to analyze this tweet";
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.textContent = EXAMPLE_DOTS[i];
    card.appendChild(dot);
    card.appendChild(document.createTextNode(example));
    card.addEventListener("click", () => {
      inputEl.value = example;
      updateCharCount();
      analyze();
    });
    chipsEl.appendChild(card);
  });

  function updateCharCount() {
    charCountEl.textContent = inputEl.value.length + " / 280";
  }
  inputEl.addEventListener("input", updateCharCount);
  updateCharCount();

  /* ----- KPI count-up animation ----- */
  function formatCount(value, format) {
    if (format === "comma") return Math.round(value).toLocaleString("en-US");
    if (format === "pct") return value.toFixed(1) + "%";
    if (format === "f3") return value.toFixed(3);
    return String(Math.round(value));
  }
  document.querySelectorAll(".kpi strong[data-count]").forEach((el) => {
    const target = parseFloat(el.getAttribute("data-count"));
    const format = el.getAttribute("data-format");
    const start = performance.now();
    const duration = 1500;
    function tick(now) {
      const p = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = formatCount(target * eased, format);
      if (p < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  });

  /* ----- scroll-reveal sections ----- */
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => entries.forEach((e) => {
        if (e.isIntersecting) {
          e.target.classList.add("in");
          observer.unobserve(e.target);
        }
      }),
      { threshold: 0.12 }
    );
    document.querySelectorAll(".reveal").forEach((el) => observer.observe(el));
  } else {
    document.querySelectorAll(".reveal").forEach((el) => el.classList.add("in"));
  }

  /* ----- model loading + inference (unchanged logic) ----- */
  async function loadModel() {
    try {
      ort.env.wasm.wasmPaths =
        "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";
      ort.env.wasm.numThreads = 1;
      const vocabResp = await fetch("model/vocab.json");
      if (!vocabResp.ok) throw new Error("vocab.json not found");
      const vocab = await vocabResp.json();
      wordToIdx = vocab.word_to_idx;
      session = await ort.InferenceSession.create("model/lstm_model.onnx", {
        executionProviders: ["wasm"]
      });
      statusEl.textContent = "✅ LSTM model loaded — ready (runs 100% in your browser)";
      statusEl.classList.add("ready");
      btnEl.disabled = false;
    } catch (err) {
      statusEl.textContent =
        "⚠️ Model failed to load. Please check your internet connection and refresh the page.";
      statusEl.classList.add("error");
      console.error(err);
    }
  }

  async function analyze() {
    const text = inputEl.value.trim();
    if (!text) {
      statusEl.textContent = "✏️ Please enter a tweet first.";
      statusEl.classList.remove("ready");
      return;
    }
    if (!session) return;
    const ids = encode(text, wordToIdx);
    if (ids.length === 0) {
      statusEl.textContent = "✏️ Please enter a tweet containing words (letters).";
      statusEl.classList.remove("ready");
      return;
    }
    btnEl.disabled = true;
    btnEl.textContent = "Analyzing…";
    try {
      const tensor = new ort.Tensor(
        "int64",
        BigInt64Array.from(ids.map((i) => BigInt(i))),
        [1, ids.length]
      );
      const output = await session.run({ input_ids: tensor });
      const probs = softmax(Array.from(output.logits.data));
      renderResult(text, probs);
      statusEl.textContent = "✅ LSTM model ready (runs 100% in your browser)";
      statusEl.classList.add("ready");
    } catch (err) {
      statusEl.textContent = "⚠️ Prediction failed. Please refresh and try again.";
      statusEl.classList.add("error");
      console.error(err);
    } finally {
      btnEl.disabled = false;
      btnEl.innerHTML = "✈️&nbsp; Analyze Sentiment";
    }
  }

  function renderResult(text, probs) {
    const best = probs.indexOf(Math.max.apply(null, probs));
    const label = LABELS[best];
    const style = LABEL_STYLE[label];
    const score = probs[2] - probs[0]; /* positive - negative, in [-1, 1] */

    document.getElementById("resultBox").hidden = false;
    document.getElementById("resultIcon").textContent = style[0];
    const labelEl = document.getElementById("resultLabel");
    labelEl.textContent = label.charAt(0).toUpperCase() + label.slice(1);
    labelEl.style.color = style[1];
    document.getElementById("resultConf").textContent =
      (probs[best] * 100).toFixed(1) + "% confidence · sentiment score " +
      (score >= 0 ? "+" : "") + score.toFixed(2);

    const bars = [
      ["barNegative", "pctNegative", probs[0]],
      ["barNeutral", "pctNeutral", probs[1]],
      ["barPositive", "pctPositive", probs[2]]
    ];
    bars.forEach(([barId, pctId, prob]) => {
      document.getElementById(pctId).textContent = (prob * 100).toFixed(1) + "%";
      const bar = document.getElementById(barId);
      bar.style.width = "0%";
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          bar.style.width = (prob * 100).toFixed(1) + "%";
        });
      });
    });

    /* sentiment meter needle */
    const needle = document.getElementById("gaugeNeedle");
    if (needle) {
      needle.style.transform =
        "rotate(" + (Math.max(-1, Math.min(1, score)) * 90).toFixed(1) + "deg)";
    }

    /* token preview: what the model actually sees */
    const chipsBox = document.getElementById("tokenChips");
    chipsBox.innerHTML = "";
    tokenize(text).slice(0, MAX_LEN).forEach((tok) => {
      const chip = document.createElement("span");
      const known = Object.prototype.hasOwnProperty.call(wordToIdx, tok);
      chip.className = "tok" + (known ? "" : " unk");
      chip.textContent = tok;
      chip.title = known ? "In vocabulary" : "Unknown word → <unk>";
      chipsBox.appendChild(chip);
    });

    /* recent-predictions feed */
    history.unshift({ text: text, label: label, conf: probs[best] });
    if (history.length > 8) history.pop();
    renderHistory();
  }

  function renderHistory() {
    historyBox.hidden = history.length === 0;
    historyList.innerHTML = "";
    history.forEach((entry) => {
      const style = LABEL_STYLE[entry.label];
      const item = document.createElement("div");
      item.className = "hist-item";
      const badge = document.createElement("span");
      badge.className = "hist-badge";
      badge.textContent = style[0] + " " + entry.label;
      badge.style.background = style[1] + "26";
      badge.style.color = style[1];
      badge.style.border = "1px solid " + style[1] + "66";
      const body = document.createElement("div");
      const textEl = document.createElement("div");
      textEl.className = "hist-text";
      textEl.textContent = entry.text;
      const confEl = document.createElement("div");
      confEl.className = "hist-conf";
      confEl.textContent = (entry.conf * 100).toFixed(1) + "% confidence";
      body.appendChild(textEl);
      body.appendChild(confEl);
      item.appendChild(badge);
      item.appendChild(body);
      historyList.appendChild(item);
    });
  }

  document.getElementById("clearHistory").addEventListener("click", () => {
    history.length = 0;
    renderHistory();
  });

  /* ----- interactive confusion matrix ----- */
  const CM_DATA = {
    rnn: [[743, 117, 48], [89, 173, 44], [33, 37, 159]],
    lstm: [[773, 93, 42], [85, 182, 39], [36, 20, 173]]
  };
  const CM_LABELS = ["Negative", "Neutral", "Positive"];
  const cmGrid = document.getElementById("cmGrid");
  const cmExplain = document.getElementById("cmExplain");

  function renderConfusionMatrix(model) {
    const matrix = CM_DATA[model];
    const max = Math.max.apply(null, matrix.flat());
    cmGrid.innerHTML = "";
    const corner = document.createElement("div");
    corner.className = "cm-corner";
    corner.textContent = "True \\ Pred";
    cmGrid.appendChild(corner);
    CM_LABELS.forEach((label) => {
      const head = document.createElement("div");
      head.className = "cm-colhead";
      head.textContent = label;
      cmGrid.appendChild(head);
    });
    matrix.forEach((row, i) => {
      const rowHead = document.createElement("div");
      rowHead.className = "cm-rowhead";
      rowHead.textContent = CM_LABELS[i];
      cmGrid.appendChild(rowHead);
      const rowTotal = row.reduce((a, b) => a + b, 0);
      row.forEach((count, j) => {
        const cell = document.createElement("div");
        cell.className = "cm-cell";
        const alpha = 0.14 + 0.8 * (count / max);
        cell.style.background = i === j
          ? "rgba(5,150,105," + alpha.toFixed(2) + ")"
          : "rgba(225,29,72," + (alpha * 0.85).toFixed(2) + ")";
        cell.style.animationDelay = (i * 3 + j) * 0.05 + "s";
        cell.innerHTML = count + "<small>" +
          (count / rowTotal * 100).toFixed(1) + "%" +
          (i === j ? " ✓" : "") + "</small>";
        const explain = () => {
          cmGrid.querySelectorAll(".cm-cell").forEach(
            (c) => c.classList.remove("sel"));
          cell.classList.add("sel");
          cmExplain.textContent = i === j
            ? "✅ " + count + " " + CM_LABELS[i].toLowerCase() +
              " tweets were correctly predicted as " +
              CM_LABELS[j].toLowerCase() + " (" +
              (count / rowTotal * 100).toFixed(1) + "% of all " +
              CM_LABELS[i].toLowerCase() + " tweets)."
            : "❌ " + count + " " + CM_LABELS[i].toLowerCase() +
              " tweets were mistakenly predicted as " +
              CM_LABELS[j].toLowerCase() + " (" +
              (count / rowTotal * 100).toFixed(1) + "% of all " +
              CM_LABELS[i].toLowerCase() + " tweets).";
        };
        cell.addEventListener("mouseenter", explain);
        cell.addEventListener("click", explain);
        cmGrid.appendChild(cell);
      });
    });
    cmExplain.textContent =
      "Hover or tap a cell to see what it means. Diagonal (green) = correct.";
  }
  document.querySelectorAll(".cm-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".cm-btn").forEach(
        (b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderConfusionMatrix(btn.getAttribute("data-cm"));
    });
  });
  if (cmGrid) renderConfusionMatrix("lstm");

  btnEl.addEventListener("click", analyze);
  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyze();
  });
  loadModel();
}
