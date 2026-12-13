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
  let session = null;
  let wordToIdx = null;

  EXAMPLES.forEach((example) => {
    const chip = document.createElement("button");
    chip.className = "chip";
    chip.type = "button";
    chip.textContent = example.length > 52 ? example.slice(0, 52) + "…" : example;
    chip.title = example;
    chip.addEventListener("click", () => {
      inputEl.value = example;
      analyze();
    });
    chipsEl.appendChild(chip);
  });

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
      renderResult(probs);
      statusEl.textContent = "✅ LSTM model ready (runs 100% in your browser)";
      statusEl.classList.add("ready");
    } catch (err) {
      statusEl.textContent = "⚠️ Prediction failed. Please refresh and try again.";
      statusEl.classList.add("error");
      console.error(err);
    } finally {
      btnEl.disabled = false;
      btnEl.textContent = "Analyze Sentiment";
    }
  }

  function renderResult(probs) {
    const best = probs.indexOf(Math.max.apply(null, probs));
    const label = LABELS[best];
    const style = {
      negative: ["🔴", "#dc2626"],
      neutral: ["⚪", "#64748b"],
      positive: ["🟢", "#16a34a"]
    }[label];
    document.getElementById("resultBox").hidden = false;
    document.getElementById("resultIcon").textContent = style[0];
    const labelEl = document.getElementById("resultLabel");
    labelEl.textContent = label.charAt(0).toUpperCase() + label.slice(1);
    labelEl.style.color = style[1];
    document.getElementById("resultConf").textContent =
      (probs[best] * 100).toFixed(1) + "% confidence";
    const bars = [
      ["barNegative", "pctNegative", probs[0]],
      ["barNeutral", "pctNeutral", probs[1]],
      ["barPositive", "pctPositive", probs[2]]
    ];
    bars.forEach(([barId, pctId, prob]) => {
      document.getElementById(pctId).textContent = (prob * 100).toFixed(1) + "%";
      requestAnimationFrame(() => {
        document.getElementById(barId).style.width = (prob * 100).toFixed(1) + "%";
      });
    });
  }

  btnEl.addEventListener("click", analyze);
  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyze();
  });
  loadModel();
}
