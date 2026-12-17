"""Local Streamlit demo — Twitter Sentiment Analysis (RNN vs LSTM).

Run locally:   streamlit run app.py
The primary deployment is the Vercel web app in web/ (in-browser ONNX inference).

Design: dark "night sky" glassmorphism over a rotating slideshow of airplane
photographs (assets/bg-*.jpg, Unsplash). Pure CSS animation — no JavaScript.
"""

import base64
import html
import json
from pathlib import Path

import streamlit as st
import torch

from src.model import build_model
from src.preprocessing import Vocab, tokenize

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
RESULTS = ROOT / "results"

EXAMPLES = [
    ("", "@SouthwestAir just had a great flight #4223 with Damion! "
           "He was the best #damionflight4223"),
    ("", "@united Thank you for the amazing flight and friendly crew today!"),
    ("", "@AmericanAir Do you happen to know if that plane will be "
           "repainted, or fly \"off into the sunset?\""),
    ("", "@united what a joke. Hang up on customers!!"),
    ("", "@SouthwestAir my flight was delayed 4 hours and nobody helped "
           "us. Worst experience ever."),
]

LABEL_STYLE = {
    "negative": ("", "#fb4d6d"),
    "neutral": ("", "#fbbf24"),
    "positive": ("", "#34d399"),
}

GITHUB_URL = ("https://github.com/rafaqatali-dev/"
              "Twitter-Sentiment-Analysis-RNN-LSTM")

def pct(value):
    """Format a fraction as a percentage, rounding half-up (0.7755 -> 77.6%)."""
    from decimal import Decimal, ROUND_HALF_UP
    q = (Decimal(str(value)) * 100).quantize(Decimal("0.1"),
                                              rounding=ROUND_HALF_UP)
    return f"{q}%"


def render(html_str):
    """st.markdown for HTML, with per-line indentation stripped.

    Streamlit's markdown parser treats lines indented by 4+ spaces as a
    code block, which would show raw HTML instead of rendering it.
    """
    cleaned = "\n".join(line.strip() for line in html_str.splitlines()
                          if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)



# --------------------------------------------------------------------------- #
# Model loading / prediction (unchanged logic)
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_predictor():
    config = json.loads((ROOT / "models" / "config.json").read_text(
        encoding="utf-8"))
    vocab = Vocab.load(ROOT / "models" / "vocab.json")
    model = build_model(config["best_model"], config["vocab_size"],
                        config["embed_dim"], config["hidden_dim"],
                        len(config["labels"]), config["dropout"])
    model.load_state_dict(torch.load(ROOT / "models" / "best_model.pt",
                                     map_location="cpu"))
    model.eval()
    metrics = None
    metrics_path = RESULTS / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return model, vocab, config, metrics


def predict(model, vocab, config, text):
    ids = vocab.encode(text)
    length = max(1, sum(1 for i in ids if i != 0))
    x = torch.tensor([ids], dtype=torch.long)
    lengths = torch.tensor([length], dtype=torch.long)
    with torch.no_grad():
        probs = torch.softmax(model(x, lengths), dim=1)[0].tolist()
    best = max(range(len(probs)), key=lambda i: probs[i])
    return config["labels"][best], probs


# --------------------------------------------------------------------------- #
# Design assets (base64 so the demo works fully offline)
# --------------------------------------------------------------------------- #
@st.cache_data
def _b64(path_str):
    return base64.b64encode(Path(path_str).read_bytes()).decode()


def img_uri(name):
    path = ASSETS / name
    if not path.exists():
        return ""
    return f"data:image/jpeg;base64,{_b64(str(path))}"


@st.cache_data
def background_html():
    """Fixed full-page slideshow: 6 airplane photos, crossfade + slow zoom."""
    slides = []
    for i in range(1, 7):
        uri = img_uri(f"bg-{i}.jpg")
        if uri:
            slides.append(
                f'<div class="bg-slide" style="background-image:url({uri});'
                f'animation-delay:{(i - 1) * 7}s"></div>')
    return ('<div class="bg-slideshow">' + "".join(slides) +
            '</div><div class="bg-overlay"></div>')


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@600;700;800&display=swap');

:root{
  --ink:#eaf2ff; --muted:#a9bedd; --sky:#38bdf8; --cyan:#22d3ee;
  --violet:#818cf8; --glass:rgba(10,18,38,.62); --glass2:rgba(13,25,52,.72);
  --border:rgba(148,197,255,.22);
}
html,body,[class*="css"]{font-family:'Inter',sans-serif;color:var(--ink);}
.stApp{background:#050a18;}
[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:transparent;}
header[data-testid="stHeader"]{background:transparent;}
[data-testid="stToolbar"],footer{display:none!important;}
.block-container{max-width:1180px;padding-top:2.2rem;padding-bottom:3rem;
  position:relative;z-index:1;}

/* ---- rotating airplane background (behind all content) ---- */
.bg-slideshow{position:fixed;inset:0;z-index:-2;overflow:hidden;background:#050a18;}
.bg-slide{position:absolute;inset:-4%;background-size:cover;background-position:center;
  opacity:0;animation:bgfade 42s infinite,bgzoom 42s infinite;}
@keyframes bgfade{0%{opacity:0}4%{opacity:1}16.6%{opacity:1}21%{opacity:0}100%{opacity:0}}
@keyframes bgzoom{0%{transform:scale(1)}21%{transform:scale(1.09)}100%{transform:scale(1.09)}}
.bg-overlay{position:fixed;inset:0;z-index:-1;pointer-events:none;
  background:linear-gradient(180deg,rgba(4,9,24,.72) 0%,rgba(4,9,24,.55) 34%,
             rgba(4,9,24,.78) 72%,rgba(3,6,16,.94) 100%);}

/* ---- sidebar ---- */
[data-testid="stSidebar"]{background:rgba(6,12,28,.82)!important;
  backdrop-filter:blur(16px);border-right:1px solid var(--border);}
[data-testid="stSidebar"] *{color:var(--ink)!important;}
[data-testid="stSidebar"] a{color:var(--sky)!important;text-decoration:none;}
.side-logo{width:92px;height:92px;border-radius:50%;object-fit:cover;display:block;
  margin:.4rem auto .7rem;border:3px solid rgba(56,189,248,.65);
  box-shadow:0 0 0 6px rgba(56,189,248,.14),0 14px 34px rgba(0,0,0,.5);}
.side-title{text-align:center;font-family:'Sora',sans-serif;font-weight:800;
  font-size:1.12rem;line-height:1.3;}
.side-sub{text-align:center;color:var(--muted)!important;font-size:.82rem;margin:.25rem 0 1rem;}
.side-h{font-family:'Sora',sans-serif;font-weight:700;font-size:.8rem;letter-spacing:.14em;
  text-transform:uppercase;color:var(--cyan)!important;margin:1.1rem 0 .45rem;}
.side-row{display:flex;justify-content:space-between;gap:.6rem;padding:.42rem .65rem;
  background:rgba(56,189,248,.07);border:1px solid rgba(148,197,255,.14);
  border-radius:10px;margin-bottom:.4rem;font-size:.86rem;}
.side-row b{color:#fff!important;}

/* ---- hero ---- */
.hero{text-align:center;padding:1.2rem 1rem .4rem;animation:rise .8s ease both;}
@keyframes rise{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:none}}
.hero-logo{width:118px;height:118px;border-radius:50%;object-fit:cover;
  border:3px solid rgba(56,189,248,.75);
  box-shadow:0 0 0 8px rgba(56,189,248,.13),0 22px 50px rgba(0,0,0,.55);
  animation:floaty 5s ease-in-out infinite;}
@keyframes floaty{0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}
.kicker{letter-spacing:.32em;font-size:.72rem;font-weight:700;color:var(--cyan);
  text-transform:uppercase;margin:1.1rem 0 .5rem;}
.hero h1{font-family:'Sora',sans-serif;font-weight:800;line-height:1.08;
  font-size:clamp(2.3rem,5.4vw,3.9rem);margin:0;color:#fff;
  text-shadow:0 6px 34px rgba(0,0,0,.55);}
.grad{background:linear-gradient(92deg,var(--sky),var(--cyan) 45%,var(--violet));
  -webkit-background-clip:text;background-clip:text;color:transparent;}
.hero-sub{max-width:760px;margin:1rem auto 0;color:#d7e6ff;font-size:1.06rem;line-height:1.65;}
.author-line{margin-top:1rem;color:var(--muted);font-size:.9rem;}
.author-line b{color:#fff;}

/* ---- KPI cards ---- */
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin:1.7rem 0 .4rem;}
@media(max-width:820px){.kpis{grid-template-columns:repeat(2,1fr);}}
.kpi{background:var(--glass);border:1px solid var(--border);border-radius:18px;
  padding:1.05rem .8rem;text-align:center;backdrop-filter:blur(14px);
  box-shadow:0 16px 40px rgba(0,0,0,.35);transition:transform .25s,border-color .25s;
  animation:rise .8s ease both;}
.kpi:hover{transform:translateY(-5px);border-color:rgba(56,189,248,.65);}
.kpi strong{display:block;font-family:'Sora',sans-serif;font-size:1.85rem;font-weight:800;
  background:linear-gradient(92deg,#fff,var(--sky));-webkit-background-clip:text;
  background-clip:text;color:transparent;}
.kpi span{color:var(--muted);font-size:.8rem;letter-spacing:.06em;text-transform:uppercase;}

/* ---- glass section cards ---- */
.st-key-analyzer-card,.st-key-result-card,.st-key-history-card,
.st-key-dataset-card,.st-key-results-card,.st-key-model-card{
  background:var(--glass);border:1px solid var(--border);border-radius:22px;
  padding:1.5rem 1.6rem 1.2rem;backdrop-filter:blur(16px);
  box-shadow:0 24px 60px rgba(0,0,0,.42);margin-top:1.4rem;}
.sec-title{font-family:'Sora',sans-serif;font-weight:800;font-size:1.45rem;color:#fff;margin:0;}
.sec-sub{color:var(--muted);margin:.35rem 0 1rem;line-height:1.55;}
.live-dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:#fb4d6d;
  margin-right:.5rem;animation:pulse 1.6s infinite;}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(251,77,109,.55)}70%{box-shadow:0 0 0 9px rgba(251,77,109,0)}100%{box-shadow:0 0 0 0 rgba(251,77,109,0)}}

/* ---- widgets ---- */
[data-testid="stTextArea"] textarea{background:rgba(4,10,26,.78)!important;color:#fff!important;
  border:1px solid var(--border)!important;border-radius:14px!important;
  font-size:1.02rem!important;line-height:1.55!important;padding:.9rem 1rem!important;}
[data-testid="stTextArea"] textarea:focus{border-color:var(--sky)!important;
  box-shadow:0 0 0 3px rgba(56,189,248,.28)!important;}
[data-testid="stTextArea"] label p{color:var(--muted)!important;font-weight:600;}
.stButton>button{background:rgba(56,189,248,.10)!important;color:#eaf2ff!important;
  border:1px solid var(--border)!important;border-radius:999px!important;
  padding:.5rem .9rem!important;font-weight:600!important;font-size:.86rem!important;
  transition:all .22s!important;backdrop-filter:blur(8px);}
.stButton>button:hover{border-color:var(--sky)!important;color:#fff!important;
  transform:translateY(-2px);box-shadow:0 10px 26px rgba(56,189,248,.28);}
[data-testid="stBaseButton-primary"]{
  background:linear-gradient(92deg,#0284c7,var(--cyan) 55%,var(--violet))!important;
  border:none!important;color:#fff!important;font-family:'Sora',sans-serif!important;
  font-size:1.05rem!important;font-weight:800!important;letter-spacing:.02em;
  padding:.85rem 1.4rem!important;border-radius:14px!important;width:100%;
  box-shadow:0 16px 38px rgba(2,132,199,.45)!important;}
[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.12);
  transform:translateY(-2px);box-shadow:0 20px 44px rgba(2,132,199,.55)!important;}
[data-testid="stImage"] img{border-radius:14px;border:1px solid var(--border);}
[data-testid="stCaptionContainer"] p{color:var(--muted)!important;text-align:center;}

/* ---- result ---- */
.result-flex{display:flex;gap:1.6rem;align-items:center;flex-wrap:wrap;}
.result-main{flex:1;min-width:260px;}
.result-label{font-family:'Sora',sans-serif;font-size:2.5rem;font-weight:800;line-height:1.05;}
.result-conf{color:var(--muted);font-size:1rem;margin:.2rem 0 1.1rem;}
.bar-row{display:grid;grid-template-columns:86px 1fr 58px;align-items:center;gap:.7rem;
  margin:.55rem 0;font-size:.92rem;}
.bar-track{height:13px;border-radius:999px;background:rgba(255,255,255,.10);overflow:hidden;}
.bar-fill{height:100%;border-radius:999px;width:var(--w);
  animation:grow 1s cubic-bezier(.22,1,.36,1) both;}
@keyframes grow{from{width:0}to{width:var(--w)}}
.fill-negative{background:linear-gradient(90deg,#e11d48,#fb7185);}
.fill-neutral{background:linear-gradient(90deg,#d97706,#fbbf24);}
.fill-positive{background:linear-gradient(90deg,#059669,#34d399);}
.bar-pct{text-align:right;font-weight:700;color:#fff;}
.gauge-wrap{text-align:center;}
.gauge-cap{color:var(--muted);font-size:.8rem;margin-top:.1rem;}
.token-chips{margin-top:1.05rem;}
.token-chips .cap{color:var(--muted);font-size:.82rem;margin-bottom:.45rem;}
.tok{display:inline-block;padding:.22rem .6rem;margin:0 .32rem .4rem 0;border-radius:999px;
  background:rgba(56,189,248,.13);border:1px solid rgba(56,189,248,.4);
  font-size:.84rem;color:#dff2ff;}
.tok.unk{background:rgba(251,191,36,.12);border-color:rgba(251,191,36,.5);color:#fde68a;}

/* ---- history feed ---- */
.hist-item{display:flex;gap:.8rem;align-items:flex-start;padding:.75rem .9rem;
  background:rgba(255,255,255,.045);border:1px solid rgba(148,197,255,.14);
  border-radius:14px;margin-bottom:.55rem;animation:rise .5s ease both;}
.hist-badge{flex:none;font-size:.74rem;font-weight:800;letter-spacing:.05em;
  padding:.28rem .6rem;border-radius:999px;text-transform:uppercase;}
.hist-text{color:#dbeafe;font-size:.93rem;line-height:1.45;word-break:break-word;}
.hist-conf{color:var(--muted);font-size:.8rem;}

/* ---- pipeline / tables / links ---- */
.pipeline{display:flex;align-items:stretch;gap:.45rem;flex-wrap:wrap;margin:.4rem 0 1.1rem;}
.pipe{flex:1;min-width:128px;text-align:center;padding:.95rem .5rem;border-radius:16px;
  background:rgba(56,189,248,.08);border:1px solid var(--border);}
.pipe.hot{background:linear-gradient(150deg,rgba(2,132,199,.5),rgba(129,140,248,.4));
  border-color:rgba(56,189,248,.7);box-shadow:0 14px 34px rgba(2,132,199,.35);}
.pipe strong{display:block;font-family:'Sora',sans-serif;color:#fff;font-size:.98rem;}
.pipe span{color:var(--muted);font-size:.8rem;line-height:1.4;}
.pipe-arrow{align-self:center;color:var(--sky);font-size:1.4rem;font-weight:800;}
table.battle{width:100%;border-collapse:collapse;font-size:.95rem;}
table.battle th,table.battle td{padding:.62rem .7rem;text-align:left;
  border-bottom:1px solid rgba(148,197,255,.15);}
table.battle th{font-family:'Sora',sans-serif;color:var(--cyan);font-size:.82rem;
  letter-spacing:.08em;text-transform:uppercase;}
table.battle td{color:#dbeafe;}
table.battle td.win{color:#fff;font-weight:800;}
.link-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin-top:1.4rem;}
@media(max-width:820px){.link-grid{grid-template-columns:1fr;}}
.link-card{display:block;text-decoration:none!important;padding:1.15rem 1.2rem;border-radius:18px;
  background:var(--glass);border:1px solid var(--border);backdrop-filter:blur(14px);
  transition:all .25s;}
.link-card:hover{transform:translateY(-5px);border-color:rgba(56,189,248,.7);
  box-shadow:0 18px 42px rgba(0,0,0,.4);}
.link-card .ic{font-size:1.55rem;}
.link-card strong{display:block;color:#fff;font-family:'Sora',sans-serif;margin:.35rem 0 .2rem;}
.link-card span{color:var(--muted);font-size:.87rem;line-height:1.45;}
.footer{text-align:center;color:var(--muted);margin-top:2.4rem;font-size:.9rem;line-height:1.7;}
.footer b{color:#fff;}

/* ---- interactive results ---- */
.cmp-row{display:grid;grid-template-columns:190px 1fr;gap:1rem;align-items:center;
  padding:.85rem 0;border-bottom:1px solid rgba(148,197,255,.12);}
.cmp-name{font-weight:700;color:#fff;font-family:'Sora',sans-serif;font-size:.95rem;}
.cmp-line{display:grid;grid-template-columns:76px 1fr 60px;align-items:center;
  gap:.7rem;margin:.32rem 0;font-size:.88rem;}
.cmp-tag{color:var(--muted);font-weight:700;font-size:.78rem;letter-spacing:.04em;}
.cmp-tag-win{color:var(--cyan);}
.cmp-fill{height:100%;border-radius:999px;width:var(--w);
  animation:grow 1.15s cubic-bezier(.22,1,.36,1) both;}
.cmp-rnn{background:linear-gradient(90deg,#475569,#94a3b8);}
.cmp-lstm{background:linear-gradient(90deg,#0284c7,var(--cyan) 55%,var(--violet));
  box-shadow:0 4px 16px rgba(56,189,248,.45);}
.cmp-pc{background:linear-gradient(90deg,#0e7490,#22d3ee);}
.cm-grid{display:grid;grid-template-columns:64px repeat(3,1fr);gap:.45rem;}
.cm-corner,.cm-colhead,.cm-rowhead{display:flex;align-items:center;
  justify-content:center;color:var(--muted);font-size:.78rem;font-weight:700;
  text-align:center;}
.cm-cell{border-radius:14px;padding:1.05rem .3rem;text-align:center;cursor:pointer;
  font-family:'Sora',sans-serif;font-weight:800;font-size:1.25rem;color:#fff;
  border:1px solid rgba(148,197,255,.18);transition:transform .18s,box-shadow .18s;}
.cm-cell small{display:block;font-family:'Inter',sans-serif;font-weight:600;
  font-size:.72rem;opacity:.85;margin-top:.15rem;}
.cm-cell:hover{transform:scale(1.06);box-shadow:0 14px 32px rgba(0,0,0,.45);
  border-color:rgba(255,255,255,.65);}
[data-testid="stRadio"] label p{color:var(--ink)!important;font-weight:600;}
</style>
"""


def gauge_svg(score):
    """Semicircle sentiment gauge; score in [-1, 1] (positive - negative)."""
    angle = max(-1.0, min(1.0, score)) * 90.0
    return f"""
    <svg width="230" height="132" viewBox="0 0 230 132">
      <path d="M 25 115 A 90 90 0 0 1 70 37" fill="none" stroke="#fb4d6d"
            stroke-width="15" stroke-linecap="round"/>
      <path d="M 78 32 A 90 90 0 0 1 152 32" fill="none" stroke="#fbbf24"
            stroke-width="15" stroke-linecap="round"/>
      <path d="M 160 37 A 90 90 0 0 1 205 115" fill="none" stroke="#34d399"
            stroke-width="15" stroke-linecap="round"/>
      <g transform="rotate({angle:.1f} 115 115)">
        <line x1="115" y1="115" x2="115" y2="48" stroke="#ffffff"
              stroke-width="4" stroke-linecap="round"/>
      </g>
      <circle cx="115" cy="115" r="9" fill="#ffffff"/>
      <text x="30" y="131" fill="#fda4af" font-size="11" font-weight="700">NEG</text>
      <text x="102" y="18" fill="#fde68a" font-size="11" font-weight="700">NEU</text>
      <text x="182" y="131" fill="#6ee7b7" font-size="11" font-weight="700">POS</text>
    </svg>"""


def result_html(label, probs, labels, text, vocab):
    icon, color = LABEL_STYLE[label]
    score = probs[labels.index("positive")] - probs[labels.index("negative")]
    bars = ""
    for name, prob in zip(labels, probs):
        bars += f"""
        <div class="bar-row"><span>{name.title()}</span>
          <div class="bar-track"><div class="bar-fill fill-{name}"
               style="--w:{prob * 100:.1f}%"></div></div>
          <span class="bar-pct">{prob:.1%}</span></div>"""
    tokens = tokenize(text)[:40]
    chips = "".join(
        f'<span class="tok{" unk" if tok not in vocab.word_to_idx else ""}">'
        f"{html.escape(tok)}</span>" for tok in tokens)
    return f"""
    <div class="result-flex">
      <div class="result-main">
        <div class="result-label" style="color:{color}">{icon} {label.title()}</div>
        <div class="result-conf">{max(probs):.1%} confidence ·
          sentiment score {score:+.2f}</div>
        {bars}
      </div>
      <div class="gauge-wrap">{gauge_svg(score)}
        <div class="gauge-cap">Sentiment meter</div></div>
    </div>
    <div class="token-chips">
      <div class="cap">What the model sees — cleaned tokens
        (<span style="color:#fde68a">amber = unknown word → &lt;unk&gt;</span>):</div>
      {chips}
    </div>"""


def main():
    logo_path = ASSETS / "logo-plane.jpg"
    st.set_page_config(
        page_title="Twitter Sentiment Analysis — RNN vs LSTM",
        page_icon=str(logo_path) if logo_path.exists() else "✈️",
        layout="wide")
    model, vocab, config, metrics = load_predictor()
    labels = config["labels"]

    render(CSS)
    render(background_html())

    if "history" not in st.session_state:
        st.session_state["history"] = []

    # ------------------------------ sidebar ------------------------------ #
    with st.sidebar:
        if logo_path.exists():
            render(
                f'<img class="side-logo" src="{img_uri("logo-plane.jpg")}">')
        render(
            '<div class="side-title">TweetSentiment<span style="color:#38bdf8">'
            '.AI</span></div><div class="side-sub">Project 02 · Deep Learning'
            '<br>Superior University, Lahore</div>')
        render('<div class="side-h">About this project</div>')
        render(
            '<div class="side-row"><span>Dataset</span><b>14,640 tweets</b></div>'
            '<div class="side-row"><span>Labels</span><b>Neg / Neu / Pos</b></div>'
            '<div class="side-row"><span>Models</span><b>RNN vs LSTM</b></div>'
            f'<div class="side-row"><span>Deployed</span><b>'
            f'{config["best_model"].upper()}</b></div>'
            '<div class="side-row"><span>Framework</span><b>PyTorch</b></div>')
        if metrics:
            render('<div class="side-h">Test-set results</div>')
            for cell in ("rnn", "lstm"):
                m = metrics["models"][cell]
                star = " ⭐" if cell == config["best_model"] else ""
                render(
                    f'<div class="side-row"><span>{cell.upper()}{star}</span>'
                    f'<b>{pct(m["test_accuracy"])} · F1 '
                    f'{m["test_macro_f1"]:.3f}</b></div>')
        render('<div class="side-h">Links</div>')
        render(
            f'- [💻 GitHub repository]({GITHUB_URL})\n'
            '- [🗂️ Dataset on Kaggle]'
            '(https://www.kaggle.com/datasets/crowdflower/'
            'twitter-airline-sentiment)\n'
            f'- [⚖️ Model weights]({GITHUB_URL}/tree/main/models)')
        render(
            '<div class="side-sub" style="margin-top:1.2rem">Background '
            'photos: Unsplash</div>')

    # ------------------------------- hero -------------------------------- #
    render(f"""
    <div class="hero">
      <img class="hero-logo" src="{img_uri('logo-plane.jpg')}" alt="Airplane logo">
      <p class="kicker">Project 02 · Deep Learning · Superior University, Lahore</p>
      <h1>Twitter Sentiment Analysis<br>using <span class="grad">RNN &amp; LSTM</span></h1>
      <p class="hero-sub">Can a neural network read a tweet and tell whether the
        customer is happy, neutral, or angry? Two recurrent models were trained
        and compared on 14,640 real airline tweets — try the winning LSTM live
        below.</p>
      <div class="kpis">
        <div class="kpi"><strong>14,640</strong><span>Tweets dataset</span></div>
        <div class="kpi"><strong>78.2%</strong><span>LSTM test accuracy</span></div>
        <div class="kpi"><strong>0.727</strong><span>LSTM macro-F1</span></div>
        <div class="kpi"><strong>3</strong><span>Sentiment classes</span></div>
      </div>
      <p class="author-line">By <b>Rafaqat Ali</b> · Roll No.
        SU92-BSCSM-F23-596 · BS Computer Science · Instructor:
        Prof. Dr. Munir Ahmad</p>
    </div>""")

    # ----------------------------- analyzer ------------------------------ #
    with st.container(key="analyzer-card"):
        render(
            '<p class="sec-title"><span class="live-dot"></span>'
            'Live Model Demonstration</p>'
            '<p class="sec-sub">Pick an example tweet or write your own — '
            'the trained LSTM analyzes it instantly.</p>')
        cols = st.columns(len(EXAMPLES))
        for col, (dot, example) in zip(cols, EXAMPLES):
            short = example.split(" ", 1)[-1]
            if col.button(f"✈️ {short[:26]}…", help=example,
                          width="stretch"):
                st.session_state["tweet"] = example
                st.session_state["show_result"] = False
        text = st.text_area(
            "Enter a tweet", key="tweet", height=96, max_chars=280,
            placeholder="e.g. @united Thank you for the amazing flight and "
                        "friendly crew today!")
        analyze = st.button("✈️  Analyze Sentiment", type="primary")

    if analyze:
        if not text.strip():
            st.warning("Please enter a tweet first.")
        elif not tokenize(text):
            st.warning("Please enter a tweet containing words (letters).")
        else:
            label, probs = predict(model, vocab, config, text)
            st.session_state["history"].insert(0, {
                "text": text.strip(), "label": label,
                "conf": max(probs), "probs": probs})
            st.session_state["history"] = st.session_state["history"][:8]
            st.session_state["show_result"] = True

    if st.session_state["history"] and st.session_state.get("show_result", True):
        latest = st.session_state["history"][0]
        with st.container(key="result-card"):
            render('<p class="sec-title">Prediction</p>')
            render(
                result_html(latest["label"], latest["probs"], labels,
                            latest["text"], vocab))

        if len(st.session_state["history"]) > 1:
            with st.container(key="history-card"):
                render('<p class="sec-title">Recent predictions</p>'
                            '<p class="sec-sub">Your latest analyzed tweets '
                            'in this session.</p>')
                items = ""
                for entry in st.session_state["history"]:
                    icon, color = LABEL_STYLE[entry["label"]]
                    items += f"""
                    <div class="hist-item">
                      <span class="hist-badge" style="background:{color}26;
                        color:{color};border:1px solid {color}66">
                        {icon} {entry['label']}</span>
                      <div><div class="hist-text">
                        {html.escape(entry['text'])}</div>
                      <div class="hist-conf">{entry['conf']:.1%} confidence
                        </div></div>
                    </div>"""
                render(items)
                if st.button("Clear history"):
                    st.session_state["history"] = []
                    st.rerun()

    # ------------------------------ dataset ------------------------------ #
    with st.container(key="dataset-card"):
        render(
            '<p class="sec-title">🗂️ Dataset</p>'
            '<p class="sec-sub"><b>Twitter US Airline Sentiment</b> '
            '(CrowdFlower / Kaggle) — 14,640 tweets about six US airlines, '
            'human-labelled Positive, Neutral, or Negative. Duplicates '
            'removed before splitting (14,427 tweets; 11,541 train / 1,443 '
            'validation / 1,443 test, stratified).</p>')
        left, right = st.columns([1.15, 1])
        with left:
            chart = RESULTS / "class_distribution.png"
            if chart.exists():
                st.image(str(chart), width="stretch",
                         caption="Class distribution — 63% negative, handled "
                                 "with balanced class weights.")
        with right:
            render("""
            <table class="battle">
              <tr><th>Label</th><th>Tweets</th><th>Share</th></tr>
              <tr><td>🔴 Negative</td><td>9,178</td><td>62.7%</td></tr>
              <tr><td>🟡 Neutral</td><td>3,099</td><td>21.2%</td></tr>
              <tr><td>🟢 Positive</td><td>2,363</td><td>16.1%</td></tr>
            </table>
            <p style="color:#a9bedd;line-height:1.6;margin-top:.9rem">
            Airlines: United, US Airways, American, Southwest, Delta,
            Virgin America (Feb 2015).<br>
            Licence: CC BY-NC-SA 4.0 — academic, non-commercial use with
            attribution.</p>""")

    # ------------------------------- model ------------------------------- #
    with st.container(key="model-card"):
        render(
            '<p class="sec-title">🧠 Model architecture</p>'
            '<p class="sec-sub">Both models share the same architecture — '
            'only the recurrent cell differs, so the comparison is fair.</p>'
            '<div class="pipeline">'
            '<div class="pipe"><strong>Input</strong><span>word indices<br>'
            '(length ≤ 40)</span></div><div class="pipe-arrow">›</div>'
            '<div class="pipe"><strong>Embedding</strong><span>100-dim word'
            '<br>vectors</span></div><div class="pipe-arrow">›</div>'
            '<div class="pipe hot"><strong>RNN / LSTM</strong><span>128 '
            'hidden<br>units</span></div><div class="pipe-arrow">›</div>'
            '<div class="pipe"><strong>Dropout</strong><span>0.3<br>'
            'regularisation</span></div><div class="pipe-arrow">›</div>'
            '<div class="pipe"><strong>Dense + Softmax</strong><span>3 '
            'classes<br>Neg / Neu / Pos</span></div></div>'
            '<p style="color:#a9bedd;line-height:1.65">'
            '<b style="color:#fff">Preprocessing:</b> lowercase → remove URLs '
            '&amp; @mentions → keep hashtag words → strip punctuation. '
            'Vocabulary of 5,030 words built on the training split only '
            '(no test leakage).<br>'
            '<b style="color:#fff">Training:</b> PyTorch · Adam (lr 0.001) · '
            'batch 64 · cross-entropy with balanced class weights · gradient '
            'clipping · early stopping on validation macro-F1.</p>')

    # ------------------------------ results ------------------------------ #
    with st.container(key="results-card"):
        render(
            '<p class="sec-title">📊 Results — RNN vs LSTM</p>'
            '<p class="sec-sub">Held-out test set (1,443 tweets). Winner '
            'selected by validation macro-F1. Hover the confusion-matrix '
            'cells to explore the predictions.</p>')
        if metrics:
            rnn, lstm = metrics["models"]["rnn"], metrics["models"]["lstm"]
            cmp_rows = [
                ("Validation accuracy", pct(rnn["val_accuracy"]),
                 rnn["val_accuracy"] * 100, pct(lstm["val_accuracy"]),
                 lstm["val_accuracy"] * 100),
                ("Validation macro-F1", f"{rnn['val_macro_f1']:.3f}",
                 rnn["val_macro_f1"] * 100, f"{lstm['val_macro_f1']:.3f}",
                 lstm["val_macro_f1"] * 100),
                ("Test accuracy", pct(rnn["test_accuracy"]),
                 rnn["test_accuracy"] * 100, pct(lstm["test_accuracy"]),
                 lstm["test_accuracy"] * 100),
                ("Test macro-F1", f"{rnn['test_macro_f1']:.3f}",
                 rnn["test_macro_f1"] * 100, f"{lstm['test_macro_f1']:.3f}",
                 lstm["test_macro_f1"] * 100),
            ]
            bars_html = '<p class="sec-title" style="font-size:1.1rem">' \
                '🏆 Model comparison</p>'
            for name, r_label, r_w, l_label, l_w in cmp_rows:
                bars_html += f"""
                <div class="cmp-row"><div class="cmp-name">{name}</div>
                  <div>
                    <div class="cmp-line"><span class="cmp-tag">RNN</span>
                      <div class="bar-track"><div class="cmp-fill cmp-rnn"
                        style="--w:{r_w:.1f}%"></div></div>
                      <span class="bar-pct">{r_label}</span></div>
                    <div class="cmp-line">
                      <span class="cmp-tag cmp-tag-win">LSTM ⭐</span>
                      <div class="bar-track"><div class="cmp-fill cmp-lstm"
                        style="--w:{l_w:.1f}%"></div></div>
                      <span class="bar-pct">{l_label}</span></div>
                  </div></div>"""
            bars_html += ('<p style="color:#a9bedd;margin-top:.8rem">The '
                          "LSTM beats the plain RNN on every metric — its "
                          'gating mechanism remembers context better. It is '
                          'the model running in the demo above.</p>')
            render(bars_html)

        c1, c2 = st.columns(2)
        with c1:
            chart = RESULTS / "training_curves.png"
            if chart.exists():
                st.image(str(chart), width="stretch",
                         caption="Training curves (loss & accuracy).")
        with c2:
            render('<p class="sec-title" style="font-size:1.1rem">'
                   '🎯 Confusion matrix (test set)</p>')
            cm_choice = st.radio(
                "Confusion matrix model", ["LSTM ⭐", "Simple RNN"],
                horizontal=True, label_visibility="collapsed")
            if metrics:
                cell = "lstm" if cm_choice.startswith("LSTM") else "rnn"
                matrix = metrics["models"][cell]["test_confusion_matrix"]
                names = ["Negative", "Neutral", "Positive"]
                peak = max(max(row) for row in matrix)
                grid = ('<div class="cm-grid">'
                        '<div class="cm-corner">True \\ Pred</div>'
                        + "".join(f'<div class="cm-colhead">{n}</div>'
                                  for n in names))
                for i, row in enumerate(matrix):
                    grid += f'<div class="cm-rowhead">{names[i]}</div>'
                    total = sum(row)
                    for j, count in enumerate(row):
                        alpha = 0.14 + 0.8 * (count / peak)
                        if i == j:
                            bg = f"rgba(5,150,105,{alpha:.2f})"
                            tip = (f"{count} {names[i].lower()} tweets "
                                   f"correctly predicted as "
                                   f"{names[j].lower()} "
                                   f"({count / total:.1%} of all "
                                   f"{names[i].lower()} tweets)")
                            mark = " ✓"
                        else:
                            bg = f"rgba(225,29,72,{alpha * 0.85:.2f})"
                            tip = (f"{count} {names[i].lower()} tweets "
                                   f"mistakenly predicted as "
                                   f"{names[j].lower()} "
                                   f"({count / total:.1%} of all "
                                   f"{names[i].lower()} tweets)")
                            mark = ""
                        grid += (f'<div class="cm-cell" title="{tip}" '
                                 f'style="background:{bg}">{count}'
                                 f'<small>{count / total:.1%}{mark}</small>'
                                 f'</div>')
                grid += '</div>'
                render(grid)
                render('<p style="color:#a9bedd;font-size:.87rem;'
                       'text-align:center;margin-top:.6rem">Rows = true '
                       'label · Columns = predicted label · Diagonal '
                       '(green) = correct. Hover a cell for details. '
                       'Neutral is the hardest class.</p>')

        # Per-class LSTM performance (results/classification_report.txt)
        per_class = [
            ("🔴 Negative", 0.8647, 0.8513, 0.8579),
            ("🟡 Neutral", 0.6169, 0.5948, 0.6057),
            ("🟢 Positive", 0.6811, 0.7555, 0.7164),
        ]
        pc_html = ('<p class="sec-title" style="font-size:1.1rem;'
                   'margin-top:1.2rem">🔍 LSTM per-class performance '
                   '(test set)</p>')
        for label, prec, rec, f1 in per_class:
            lines = ""
            for name, val in (("Precision", prec), ("Recall", rec),
                              ("F1", f1)):
                lines += f"""
                    <div class="cmp-line"><span class="cmp-tag">{name}</span>
                      <div class="bar-track"><div class="cmp-fill cmp-pc"
                        style="--w:{val * 100:.1f}%"></div></div>
                      <span class="bar-pct">{val:.3f}</span></div>"""
            pc_html += (f'<div class="cmp-row"><div class="cmp-name">'
                        f'{label}</div><div>{lines}</div></div>')
        pc_html += ('<p style="color:#a9bedd;margin-top:.8rem">Negative '
                    'tweets are detected best; neutral is hardest because '
                    'it sits between the two emotional extremes.</p>')
        render(pc_html)

    # ------------------------------- links ------------------------------- #
    render(f"""
    <div class="link-grid">
      <a class="link-card" href="{GITHUB_URL}" target="_blank">
        <span class="ic">💻</span><strong>GitHub Repository</strong>
        <span>Source code, dataset &amp; trained model weights</span></a>
      <a class="link-card" href="{GITHUB_URL}/blob/main/docs/REPORT.pdf"
         target="_blank">
        <span class="ic">📄</span><strong>Project Report (PDF)</strong>
        <span>Problem, dataset, architecture, training &amp; results</span></a>
      <a class="link-card" href="{GITHUB_URL}/blob/main/docs/PRESENTATION.pptx"
         target="_blank">
        <span class="ic">📊</span><strong>Presentation (PPTX)</strong>
        <span>11 slides with speaker notes</span></a>
    </div>
    <div class="footer">
      <b>Rafaqat Ali</b> · Roll No. SU92-BSCSM-F23-596 · BS Computer Science<br>
      Superior University, Lahore · Deep Learning · Instructor:
      Prof. Dr. Munir Ahmad<br>
      Built with PyTorch · Streamlit · Background photos: Unsplash
    </div>""")


if __name__ == "__main__":
    main()
