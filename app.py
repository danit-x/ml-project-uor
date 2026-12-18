"""URLSentra demo UI: paste a URL, see what each of the four models says and why.

    streamlit run app.py

Needs the models written by `python main.py` (saved_models/). Scoring is
demo.score_url(), the same code as `python demo.py --url`, so the UI and the
command line always agree. Data and models load once per server (cached).
"""
import html

import streamlit as st

import demo

EXAMPLES = {  # held-out test URLs (true label known) and one made-up URL
    "Phishing": "http://attloginpage33121.square.site/",
    "Legitimate": "https://www.sacu.int",
    "New link": "http://paypal-account-verify.secure-login.xyz/update?id=8812",
}
HIGHLIGHT = "Logistic Regression"  # the model shown first and explained; change here to highlight another
NOTES = {"Logistic Regression": "Best test F1 (0.9973)", "Random Forest": "Serves the calibrated risk score",
         "Decision Tree": "Easiest to inspect", "SVM": "Supplementary"}
BAND = {"Low": ("#1E7B55", "Low risk"), "Medium": ("#B7791F", "Medium risk"), "High": ("#B42318", "High risk")}
SAY = {  # one plain sentence per url_engineered feature, from its value
    "URLLength": lambda v: f"The link is {v:g} characters long",
    "DomainLength": lambda v: f"The site name is {v:g} characters long",
    "IsDomainIP": lambda v: "The site is a raw IP address" if v else "The site is a name, not an IP address",
    "CharContinuationRate": lambda v: f"Letter/digit runs in the site name: {v:.2f} (1 = one clean run)",
    "TLDLegitimateProb": lambda v: f"How often legitimate sites use this ending (.com, .xyz ...): {v:.4f} (0 = rarely)",
    "URLCharProb": lambda v: f"How usual the characters are: {v:.3f}",
    "TLDLength": lambda v: f"The ending is {v:g} letters long",
    "NoOfSubDomain": lambda v: f"It has {v:g} subdomain{'' if v == 1 else 's'} (parts before the site name)",
    "HasObfuscation": lambda v: "It hides characters with %-codes" if v else "No hidden %-coded characters",
    "NoOfObfuscatedChar": lambda v: f"{v:g} hidden %-coded characters",
    "ObfuscationRatio": lambda v: f"{v:.0%} of the link is %-coded",
    "NoOfLettersInURL": lambda v: f"It has {v:g} letters",
    "LetterRatioInURL": lambda v: f"{v:.0%} of the link is letters",
    "NoOfDegitsInURL": lambda v: f"It has {v:g} digit{'' if v == 1 else 's'}",
    "DegitRatioInURL": lambda v: f"{v:.0%} of the link is digits",
    "NoOfEqualsInURL": lambda v: f"It has {v:g} '=' sign{'' if v == 1 else 's'}",
    "NoOfQMarkInURL": lambda v: f"It has {v:g} '?' mark{'' if v == 1 else 's'}",
    "NoOfAmpersandInURL": lambda v: f"It has {v:g} '&' sign{'' if v == 1 else 's'}",
    "NoOfOtherSpecialCharsInURL": lambda v: f"It has {v:g} other symbol{'' if v == 1 else 's'} (besides = ? &)",
    "SpacialCharRatioInURL": lambda v: f"{v:.0%} of the link is symbols",
    "url_path_depth": lambda v: f"The path has {v:g} folder level{'' if v == 1 else 's'}",
    "url_longest_path_segment": lambda v: f"The longest path part is {v:g} characters",
    "url_query_field_count": lambda v: f"It has {v:g} query field{'' if v == 1 else 's'} (?a=..&b=..)",
}

CSS = """<style>
:root{--ink:#18233A;--muted:#5B6577;--rule:#D9DEE6;--paper:#F7F8FA;--low:#1E7B55;--mid:#B7791F;--high:#B42318}
.stApp{background:var(--paper);color:var(--ink)}
#MainMenu,footer,header[data-testid="stHeader"]{visibility:hidden}
.block-container{max-width:820px;padding-top:2.5rem}
.stFormSubmitButton button{background:var(--ink);border-color:var(--ink);color:#fff}
.stFormSubmitButton button:hover{background:#2C3A5A;border-color:#2C3A5A;color:#fff}
button[kind="tertiary"],button[kind="tertiary"]:hover,button[kind="tertiary"]:focus{color:#3E6A9E!important}
button[kind="tertiary"] p{text-decoration:underline;text-underline-offset:3px}
h1.brand{font:700 2.4rem/1.1 "Segoe UI Variable Display","Segoe UI",system-ui,sans-serif;letter-spacing:-.02em;margin:0;color:var(--ink)}
p.lede{color:var(--muted);font-size:1.05rem;margin:.35rem 0 1.4rem}
.url{font:500 1.45rem/1.35 "Cascadia Mono",Consolas,monospace;word-break:break-all;margin:1.6rem 0 .2rem}
.url .s{color:var(--muted)} .url .h{color:var(--ink);font-weight:700} .url .p{color:#3E6A9E}
.facts{color:var(--muted);margin:0 0 1.2rem}
.m{display:grid;grid-template-columns:30% 1fr 8.5rem;gap:1rem;align-items:center;padding:.75rem .9rem;border-top:1px solid var(--rule)}
.m .n{font-weight:500} .m .n small{display:block;color:var(--muted);font-weight:400;font-size:.8rem}
.m.pick{background:#fff;border:2px solid var(--ink);border-radius:8px;padding:1.05rem .9rem;margin-bottom:.4rem}
.m.pick .n{font-weight:700;font-size:1.1rem}
.m.pick .n small{color:var(--ink);font-weight:600}
.v{text-align:right;font-weight:700;line-height:1.15} .v small{display:block;font-weight:500;color:var(--muted);font-size:.85rem}
.m.pick .v{font-size:1.25rem}
.scale{position:relative;height:10px;display:flex}
.zl{background:#CFE8DC;border-radius:5px 0 0 5px;width:30%} .zm{background:#F3E2C2;width:40%}
.zh{background:#F2CFCB;border-radius:0 5px 5px 0;width:30%}
.pin{position:absolute;top:-6px;bottom:-6px;width:3px;background:var(--ink);border-radius:2px;
     transform:translateX(-50%);animation:slide .9s cubic-bezier(.2,.8,.2,1) both}
@keyframes slide{from{left:0}}
@media (prefers-reduced-motion:reduce){.pin{animation:none}}
.note{color:var(--mid);font-size:.9rem;margin:.8rem 0 0}
.small{color:var(--muted);font-size:.85rem;margin:.6rem 0 0}
h3.why{font-size:1.05rem;margin:2rem 0 .3rem;color:var(--ink)}
.r{display:flex;gap:.9rem;align-items:center;padding:.6rem 0;border-top:1px solid var(--rule)}
.tag{flex:none;width:6.5rem;text-align:center;font-size:.8rem;font-weight:600;padding:.15rem 0;border-radius:4px}
.tag.up{background:#F2CFCB;color:var(--high)} .tag.down{background:#CFE8DC;color:var(--low)}
@media (max-width:640px){.m{grid-template-columns:1fr 7rem}.m .scale{grid-column:1/-1;order:3}}
</style>"""


@st.cache_resource(show_spinner="Loading the models and dataset (about a minute, only once)...")
def context():
    return demo.load_context()


def url_html(url):
    scheme, _, rest = url.partition("://")
    cut = min([i for i in (rest.find("/"), rest.find("?")) if i >= 0], default=len(rest))
    e = html.escape
    return (f'<div class="url"><span class="s">{e(scheme)}://</span><span class="h">{e(rest[:cut])}</span>'
            f'<span class="p">{e(rest[cut:])}</span></div>')


def model_html(m):
    color, title = BAND[m["band"]]
    pick = m["name"] == HIGHLIGHT
    note = f"<small>{html.escape(NOTES.get(m['name'], ''))}</small>"
    return (f'<div class="m{" pick" if pick else ""}"><div class="n">{m["name"]}{note}</div>'
            f'<div class="scale"><div class="zl"></div><div class="zm"></div><div class="zh"></div>'
            f'<div class="pin" style="left:{m["score"] * 100:.1f}%"></div></div>'
            f'<div class="v" style="color:{color}">{title}<small>{m["predicted"]}, {m["score"]:.2f}</small></div></div>')


def reasons_html(reasons):
    rows = []
    for _, r in reasons.iterrows():
        say = SAY.get(r["feature"], lambda v, f=r["feature"]: f"{f} = {v:.3g}")(float(r["value"]))
        tag = ('<span class="tag up">Raises risk</span>' if r["contribution"] > 0
               else '<span class="tag down">Lowers risk</span>')
        rows.append(f'<div class="r" title="{html.escape(r["feature"])}">{tag}<span>{html.escape(say)}</span></div>')
    return "".join(rows)


def pick(url):
    st.session_state.box = url
    st.session_state.target = url


st.set_page_config(page_title="URLSentra", page_icon="🔎", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<h1 class="brand">URLSentra</h1><p class="lede">Check how phishing-like a link looks '
            'to each of our four models.</p>', unsafe_allow_html=True)

try:
    ctx = context()
except SystemExit as err:  # demo.load_models / test_rows exit with a clear message
    st.error(str(err))
    st.stop()

with st.form("check", border=False):
    left, right = st.columns([5, 1], vertical_alignment="bottom")
    left.text_input("Link", key="box", placeholder="Paste a link", label_visibility="collapsed")
    if right.form_submit_button("Check", type="primary", use_container_width=True):
        st.session_state.target = st.session_state.box
cols = st.columns([1, 1, 1, 3])
for col, (name, url) in zip(cols, EXAMPLES.items()):
    col.button(name, on_click=pick, args=(url,), type="tertiary")

target = st.session_state.get("target", "").strip()
if target:
    try:
        out = demo.score_url(target, ctx, top=3, explain_with=HIGHLIGHT)
    except ValueError as err:
        st.error(f"Not a link: {err}")
        st.stop()
    label = "Not in the dataset" if out["label"] == "unknown" else f'Dataset label: {out["label"]}'
    models = sorted(out["models"], key=lambda m: m["name"] != HIGHLIGHT)  # highlighted model first
    chosen = next((m for m in models if m["name"] == HIGHLIGHT), None)
    note = ('<p class="note">Not from the dataset: scores reflect the dataset\'s URL format, '
            'not real-world safety.</p>') if out["source"] == "outside" else ""
    why = ""
    if chosen is not None:
        why = (f'<h3 class="why">Why {HIGHLIGHT} says {chosen["predicted"]}</h3>' + reasons_html(out["reasons"]))
    st.markdown(url_html(out["url"]) + f'<p class="facts">{label}</p>'
                + "".join(model_html(m) for m in models)
                + '<p class="small">Bands: Low below 0.3, High from 0.7. Only the Random Forest and SVM '
                  'scores are calibrated probabilities.</p>' + note + why,
                unsafe_allow_html=True)
