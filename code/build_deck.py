"""Builds ../AI_Optimizer_Discovery.pptx in the plain style of the sample decks:
white slides, large black title top-left, grey bullet text, figures from ../figures."""
import json
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image

FIG = "../figures"
OUT = "../AI_Optimizer_Discovery.pptx"                       # public copy, no speaker notes
OUT_NOTES = "../AI_Optimizer_Discovery_with_notes.pptx"      # private copy, git-ignored
# Speaker notes live in speaker_notes.json (git-ignored, keyed by slide title). Without it the deck has no notes.
NOTES = json.load(open("speaker_notes.json")) if os.path.exists("speaker_notes.json") else {}
BLACK, GREY, LIGHT = RGBColor(0, 0, 0), RGBColor(0x59, 0x59, 0x59), RGBColor(0xF2, 0xF2, 0xF2)
BLUE, VIOLET = RGBColor(0x25, 0x7D, 0xE0), RGBColor(0x6A, 0x4C, 0xE2)
FONT = "Arial"
W, H = 13.333, 7.5

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
A = json.load(open("../results/analysis.json"))
T = json.load(open("../results/test_results.json"))


import re
_TOK = re.compile(r"(_\{[^}]*\}|\^\{[^}]*\}|[∇⟨⟩‖])")


def _run(p, text, size, color, bold=False, italic=False, font=FONT):
    """Adds runs; supports _{sub}, ^{sup}; math symbols missing from Arial use Cambria Math."""
    r = None
    for tok in _TOK.split(text):
        if not tok:
            continue
        base, f, t = 0, font, tok
        if tok.startswith("_{"):
            base, t = -25000, tok[2:-1]
        elif tok.startswith("^{"):
            base, t = 30000, tok[2:-1]
        elif tok in "∇⟨⟩‖":
            f = "Cambria Math"
        r = p.add_run(); r.text = t
        r.font.size, r.font.color.rgb, r.font.bold, r.font.italic, r.font.name = Pt(size), color, bold, italic, f
        if base:
            r.font._element.set("baseline", str(base))
    return r


def _set_notes(s, key):
    if key in NOTES:
        s.notes_slide.notes_text_frame.text = NOTES[key]


def new_slide(title):
    s = prs.slides.add_slide(BLANK)
    tb = s.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(W - 1.2), Inches(1.0))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.TOP
    _run(tf.paragraphs[0], title, 36, BLACK)
    _set_notes(s, title)
    return s


def bullets(s, items, x=0.6, y=1.45, w=W - 1.2, h=5.6, size=20, gap=8, mid=False):
    """items: str or (str, level) ; level-1 items are smaller sub-bullets."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    if mid:
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    first = True
    for it in items:
        text, lvl = (it, 0) if isinstance(it, str) else it
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(gap if lvl == 0 else max(4, gap // 2))
        marker = "●  " if lvl == 0 else "○  "
        indent = "" if lvl == 0 else "      "
        _run(p, indent + marker, size - 6 if lvl == 0 else size - 8, GREY)
        # allow **bold** segments
        parts = text.split("**")
        for i, part in enumerate(parts):
            if part:
                _run(p, part, size if lvl == 0 else size - 3, GREY, bold=(i % 2 == 1))
    return tb


def image(s, name, x, y, w=None, h=None):
    path = f"{FIG}/{name}.png"
    iw, ih = Image.open(path).size
    if w and h:  # fit inside box, keep aspect, centre
        sc = min(w / iw, h / ih); ww, hh = iw * sc, ih * sc
        x, y, w, h = x + (w - ww) / 2, y + (h - hh) / 2, ww, hh
    elif w:
        h = w * ih / iw
    else:
        w = h * iw / ih
    s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))


def caption(s, text, x, y, w, size=12):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.5))
    tb.text_frame.word_wrap = True
    _run(tb.text_frame.paragraphs[0], text, size, GREY, italic=True)


def box(s, x, y, w, h, text, fill=LIGHT, color=BLACK, size=16, bold=False):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.line.fill.background()
    sh.adjustments[0] = 0.12
    tf = sh.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for m in ("margin_left", "margin_right"):
        setattr(tf, m, Inches(0.12))
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        _run(p, ln, size if i == 0 else size - 3, color, bold=(bold and i == 0))
    return sh


def arrow(s, x, y, w=0.45, h=0.35):
    a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid(); a.fill.fore_color.rgb = RGBColor(0xBF, 0xBF, 0xBF); a.line.fill.background()


def table(s, rows, x, y, w, col_w=None, size=14, h_row=0.42, bold_first_col=False):
    nr, nc = len(rows), len(rows[0])
    t = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(h_row * nr)).table
    if col_w:
        for j, cw in enumerate(col_w):
            t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j); c.text = ""
            c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0x40, 0x40, 0x40) if i == 0 else (
                LIGHT if i % 2 == 0 else RGBColor(0xFF, 0xFF, 0xFF))
            p = c.text_frame.paragraphs[0]
            _run(p, str(val), size, RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else BLACK,
                 bold=(i == 0 or (bold_first_col and j == 0)))
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.04)
    return t


# =================================================================== slides
# 1 Title
s = prs.slides.add_slide(BLANK)
tb = s.shapes.add_textbox(Inches(0.9), Inches(2.0), Inches(W - 1.8), Inches(2.2)); tf = tb.text_frame; tf.word_wrap = True
_run(tf.paragraphs[0], "Can AI Discover a Better Gradient-Based Optimization Algorithm?", 44, BLACK)
p = tf.add_paragraph(); p.space_before = Pt(18)
_run(p, "Using an LLM to propose optimizer update rules, then testing them with math and experiments", 22, GREY)
tb = s.shapes.add_textbox(Inches(0.9), Inches(5.3), Inches(W - 1.8), Inches(1.0)); tf = tb.text_frame
_run(tf.paragraphs[0], "01:640:495:01 Selected Topics in Math  -  Final Project", 20, GREY)
p = tf.add_paragraph(); _run(p, "Bhavisha Alwani", 20, GREY)
_set_notes(s, '__title__')

# 2 Outline
s = new_slide("Outline")
bullets(s, ["Research question and the intuition", "Background: gradient descent, momentum, convergence rates",
            "Related work: symbolic discovery of optimizers (Chen et al., 2023)",
            "Method: LLM proposals, fair tuning, held-out testing",
            "Verification: gradient checks, theory, statistics, novelty check",
            "Results on held-out functions", "Same prompt sent to ChatGPT and Gemini",
            "Difficulties, limitations and conclusion"], size=24, gap=12, mid=True, h=5.4, y=1.5)

# 4 Research question
s = new_slide("Research Question and Objectives")
box(s, 0.6, 1.5, W - 1.2, 1.6,
    "Can a large language model generate a gradient-based update rule that converges faster or more reliably than standard optimizers across different mathematical functions?",
    size=24, bold=False)
bullets(s, ["Compare LLM rules with gradient descent, momentum and Nesterov",
            "Measure speed, reliability and learning-rate sensitivity",
            "Test on functions the LLM **never saw**"],
        y=3.3, h=3.8, size=28, gap=30, mid=True)

# 4b Intuition: key words
s = new_slide("The Intuition: Finding the Lowest Point")
bullets(s, ["The function is a **landscape**; we want its **lowest point**",
            "**Gradient:** the uphill direction, so each step goes the opposite way",
            "**Learning rate η:** step length. Too short crawls; too long bounces",
            "**Momentum:** a rolling ball that keeps speed from earlier steps",
            "**Condition number κ:** how stretched the valley is (bigger = harder)",
            "**Converge:** get as close to the bottom as we want"],
        y=1.5, h=5.4, size=26, gap=20, mid=True)

# 4c Intuition: picture
s = new_slide("Why It's Hard: Stretched Valleys")
image(s, "intuition", 0.6, 1.45, w=W - 1.2, h=4.7)
bullets(s, ["**The goal:** keep momentum's speed, without the zig-zag or the overshoot"], y=6.2, h=0.9, size=24)

# 5 Background math
s = new_slide("Background: Gradient Descent, Momentum, Nesterov")
bullets(s, ["**Gradient descent:**   x_{t+1} = x_{t} - η ∇f(x_{t})",
            "**Momentum:**   v_{t+1} = β v_{t} + ∇f(x_{t}),    x_{t+1} = x_{t} - η v_{t+1}",
            "**Nesterov:** momentum that looks ahead:   x_{t+1} = x_{t} - η (∇f(x_{t}) + β v_{t+1})",
            "Quadratic with κ = L/μ: the error shrinks by a factor ρ each step",
            ("Gradient descent:  ρ = (κ - 1)/(κ + 1)", 1),
            ("Momentum:  ρ = (√κ - 1)/(√κ + 1)", 1),
            "**In words:** ρ near 1 = slow. At κ = 1000, GD needs ~3,450 steps where momentum needs ~110"],
        y=1.5, h=5.4, size=24, gap=20, mid=True)

# 6 Related work
s = new_slide("Related Work")
bullets(s, ["**Chen et al. (2023):** evolutionary search over optimizer code found **Lion**",
            ("Lesson: test discovered rules on held-out tasks", 1),
            "**Classic adaptive steps:** Barzilai-Borwein (1988), Rprop (1993), adaptive restart (2015)",
            "**This project:** the same propose, verify, test loop, with an LLM"],
        y=1.5, h=5.4, size=28, gap=32, mid=True)

# 7 Method pipeline
s = new_slide("Method: Propose, Verify, Tune, Test")
steps = [("1. LLM proposes", "3 rules"), ("2. Implement", "same interface"),
         ("3. Verify", "gradients, theory"), ("4. Tune", "tuning functions"),
         ("5. LLM round 2", "1 improved rule"), ("6. Final test", "held-out, once")]
bw, gap, y0 = 1.72, 0.42, 2.0
for i, (a, b) in enumerate(steps):
    x = 0.6 + i * (bw + gap)
    box(s, x, y0, bw, 1.45, a + "\n" + b, fill=(RGBColor(0xE4, 0xDE, 0xFB) if i in (0, 4) else
                                               (RGBColor(0xDD, 0xEB, 0xFA) if i == 5 else LIGHT)), size=18, bold=True)
    if i < len(steps) - 1:
        arrow(s, x + bw + 0.0, y0 + 0.55, w=gap, h=0.35)
bullets(s, ["Learning rate η = c / L, so one constant c transfers between functions",
            "Same tuning grid for every method",
            "Success: gap ≤ 10^{-8} within 10,000 iterations"],
        y=4.0, h=3.0, size=22)

# 8 Test functions
s = new_slide("Test Functions: Tuning Set vs. Held-Out Set")
table(s, [["", "Function", "Why"],
          ["Tuning", "Quadratic 2-D, κ = 4", "easy bowl"],
          ["Tuning", "Quadratic 2-D, κ = 100", "narrow bowl"],
          ["Tuning", "Rosenbrock 2-D", "curved valley"],
          ["Held-out", "Rotated quadratic 10-D, κ = 1000", "badly conditioned"],
          ["Held-out", "Rosenbrock 6-D", "has a local minimum"],
          ["Held-out", "Himmelblau 2-D", "four minima"],
          ["Held-out", "Logistic regression 10-D", "real ML loss"]],
      0.6, 1.55, W - 1.2, col_w=[1.8, 5.6, W - 1.2 - 7.4], size=18, h_row=0.58, bold_first_col=True)
caption(s, "Held-out functions: 30 new starts each, run once.", 0.6, 6.4, W - 1.2, 16)

# 9 How the LLM was used
s = new_slide("How the AI Was Used")
bullets(s, ["**AI as inventor:** Claude Opus 5.5 proposed 3 rules, then 1 improved rule from tuning scores",
            "**Blind by design:** it saw only the 3 tuning functions; the held-out set was run once, after freezing",
            "**AI as coding assistant:** NumPy code and analysis, all checked by tests",
            "**Cross-check:** the same prompt was sent to ChatGPT and Gemini",
            "**Never trusted blindly:** every claim checked by math, held-out data and a literature search"],
        y=1.5, h=5.4, size=26, gap=24, mid=True)

# 9b Prompt design
s = new_slide("Prompt Design: Making the AI's Ideas Testable")
_pb = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(1.5), Inches(6.0), Inches(5.4))
_pb.fill.solid(); _pb.fill.fore_color.rgb = LIGHT; _pb.line.fill.background(); _pb.adjustments[0] = 0.05
_tf = _pb.text_frame; _tf.word_wrap = True; _tf.vertical_anchor = MSO_ANCHOR.MIDDLE
for m in ("margin_left", "margin_right"):
    setattr(_tf, m, Inches(0.3))
for i, (t, b) in enumerate([("Round-1 prompt (shortened)", True),
                            ("Baselines: gradient descent and momentum (equations given)", False),
                            ("Allowed: current and previous gradients and iterates", False),
                            ("Not allowed: Hessians, extra function evaluations", False),
                            ("Functions: a simple quadratic, an ill-conditioned one (κ = 100), 2-D Rosenbrock", False),
                            ("Task: 3 rules, each with equations, intuition, the failure mode it fixes, hyper-parameters", False)]):
    _p = _tf.paragraphs[0] if i == 0 else _tf.add_paragraph()
    _p.space_after = Pt(12)
    _run(_p, t, 22 if b else 19, BLACK, bold=b, italic=not b)
bullets(s, ["**Gradients only** → same cost per step as momentum",
            "**Failure mode** → each idea becomes a testable prediction",
            "**Held-out functions never shown** → no tailoring",
            "**Round 2 sees only scores** → feedback loop, as in Chen et al."],
        x=7.0, y=1.5, w=W - 7.6, h=5.4, size=24, gap=26, mid=True)

# 10 Round-1 proposals
s = new_slide("LLM Proposals (Round 1)")
box(s, 0.6, 1.55, 3.9, 4.6, "AAM\nAgreement-Adaptive Momentum\n\ncos_{t} = g_{t} · g_{t-1} / (‖g_{t}‖ ‖g_{t-1}‖)\n"
    "β_{t} = β_{max} (1 + cos_{t}) / 2\nv ← β_{t} v + g,   x ← x - η v",
    fill=RGBColor(0xDD, 0xEB, 0xFA), size=24, bold=True)
box(s, 4.72, 1.55, 3.9, 4.6, "SEC\nSecant Step Size\n\ns = x_{t} - x_{t-1},  y = g_{t} - g_{t-1}\n"
    "η_{t} = s^{T}s / s^{T}y\nx ← x - η_{t} g",
    fill=RGBColor(0xFD, 0xE6, 0xD9), size=24, bold=True)
box(s, 8.84, 1.55, 3.9, 4.6, "SAPS\nPer-Coordinate Steps\n\nsign same: η_{i} ← 1.2 η_{i}\n"
    "sign flipped: η_{i} ← 0.5 η_{i}\nx_{i} ← x_{i} - η_{i} g_{i}",
    fill=RGBColor(0xD6, 0xF3, 0xEC), size=24, bold=True)

# 10b Math behind the rules
s = new_slide("Why the Rules Make Sense: Two Short Derivations")
bullets(s, ["**SEC on a quadratic** f(x) = ½ x^{T}Ax:   g = Ax,  so  y = As",
            ("1/η_{t} = s^{T}As / s^{T}s, an average curvature, so it lies in [μ, L]", 1),
            ("But η_{t} > 2/L can happen → steps are not monotone", 1),
            "**AAM in a narrow valley:**",
            ("Zig-zag across the valley:  g_{t} ≈ -g_{t-1}  →  cos ≈ -1  →  β_{t} ≈ 0", 1),
            ("Along the valley floor:  g_{t} ≈ g_{t-1}  →  cos ≈ 1  →  β_{t} ≈ β_{max}", 1)],
        y=1.5, h=4.6, size=26, gap=18, mid=True)
bullets(s, ["**In words:** SEC sizes its own step from how fast the slope changes; AAM brakes when the path zig-zags"],
        y=6.1, h=1.0, size=22)

# 10c Code
s = new_slide("Implementation: the LLM's Rule in NumPy")
_cb = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.5), Inches(7.7), Inches(4.6))
_cb.fill.solid(); _cb.fill.fore_color.rgb = LIGHT; _cb.line.fill.background()
_tf = _cb.text_frame; _tf.word_wrap = True; _tf.vertical_anchor = MSO_ANCHOR.MIDDLE
for m in ("margin_left", "margin_right"):
    setattr(_tf, m, Inches(0.25))
_code = ['class AAM:  # proposed by the LLM, round 1',
         '  def step(self, X, G, s, eta):',
         '    cos = rowdot(G, s["gprev"]) / (',
         '        norm(G) * norm(s["gprev"]) + EPS)',
         '    beta = self.beta_max * 0.5 * (1 + cos)',
         '    s["v"] = beta * s["v"] + G',
         '    s["gprev"] = G.copy()',
         '    return X - eta * s["v"]']
for i, ln in enumerate(_code):
    _p = _tf.paragraphs[0] if i == 0 else _tf.add_paragraph()
    _p.space_after = Pt(4)
    _ind = len(ln) - len(ln.lstrip(" "))
    _run(_p, "\u00a0" * _ind + ln.lstrip(" "), 20, BLACK, font="Courier New")
caption(s, "From code/optimizers.py (shortened)", 0.6, 6.2, 7.7, 14)
bullets(s, ["**One interface** for all 7 methods: init, step",
            "**30 starts at once:** each row of X is one run",
            "**verify.py:** gradient and convergence-rate checks"],
        x=8.6, y=1.5, w=W - 9.2, h=4.6, size=24, gap=26, mid=True)

# 11 Tuning results + round 2
tb = json.load(open("../results/tuning_best.json"))
_tn = "; ".join(f"{n}: c = {b['c']:.3g}, beta = {b['kw'].get('beta', b['kw'].get('beta_max', '-'))}" for n, b in tb.items())
s = new_slide("Tuning Results and the Round-2 Proposal")
rows = [["Method", "Quad κ=4", "Quad κ=100", "Rosenbrock"]]
for n, b in tb.items():
    it = [10 ** v for v in b["per_problem"]]
    cell = lambda k: (f"{it[k]:.0f} it." if b["success"][k] == 1 else f"{b['success'][k]:.0%} solved")
    rows.append([n, cell(0), cell(1), cell(2)])
table(s, rows, 0.6, 1.5, 7.6, col_w=[2.8, 1.5, 1.6, 1.7], size=16, h_row=0.6)
box(s, 8.55, 1.5, 4.2, 4.8, "SEC-AAM (round 2)\n\nSEC step size\n+ AAM momentum test\n+ if f rises: halve step,\nreset momentum",
    fill=RGBColor(0xE4, 0xDE, 0xFB), size=24, bold=True)

# 12 Verification
s = new_slide("Verification Methods")
bullets(s, ["**Gradients:** match finite differences (error ≤ 1.5·10^{-9})",
            "**Theory:** measured rates match the formulas (chart)",
            "**Fair test:** same tuning budget; held-out set run once",
            "**Statistics and novelty:** later slides; ablation in backup"],
        x=0.6, y=1.7, w=6.4, size=22, gap=22)
image(s, "theory_check", 7.2, 1.6, w=5.6)
caption(s, "Lines = theory, markers = measured", 7.2, 1.6 + 5.6 * 857 / 1509 + 0.1, 5.6, 12)

# 13 Results summary
s = new_slide("Results: Held-Out Functions")
image(s, "test_summary", 0.6, 1.35, w=8.3)
p = A["paired"]
bullets(s, ["**SEC-AAM** (round 2): ≥ 90 % solved on every function",
            f"Rotated quadratic: {1/p['Rotated Quadratic-10D (k=1000)']['SEC-AAM (LLM r2)']['ratio']:.1f}× faster than Nesterov",
            f"Rosenbrock-6D: {1/p['Rosenbrock-6D']['SEC-AAM (LLM r2)']['ratio']:.1f}× faster, 90 % vs 67 % solved",
            "Himmelblau and logistic: tied with momentum",
            "**SAPS** failed to generalize: diverged on 27/30 Rosenbrock-6D starts"],
        x=9.1, y=1.45, w=3.85, size=16)

# 14 Convergence curves
s = new_slide("Convergence on the Held-Out Functions")
image(s, "convergence_test", 0.5, 1.6, w=W - 1.0)
caption(s, "Median over 30 starts. Grey dashed and dotted lines = classic baselines; coloured solid lines = LLM-proposed rules. "
           "Dotted line = success threshold 10^{-8}.", 0.6, 5.0, W - 1.2, 14)
bullets(s, ["Hard functions (left two): AAM and SEC-AAM beat every baseline. Easy ones (right two): small differences"],
        y=5.6, h=1.2, size=18)

# 15 Rosenbrock paths
s = new_slide("Why It Works: Paths on the Rosenbrock Valley")
image(s, "rosenbrock_paths", 0.9, 1.4, w=W - 1.8)
bullets(s, ["Nesterov overshoots across the valley walls (zig-zag at the start)",
            "AAM / SEC-AAM: when consecutive gradients disagree, momentum switches off; along the valley floor it switches back on"],
        y=5.45, h=1.6, size=18)

# 16 Rosenbrock-6D outcomes
s = new_slide("A Closer Look: Failures That Were Not Failures")
image(s, "rosen6_outcomes", 0.6, 1.4, w=7.9)
r6 = A["rosen6"]
bullets(s, ["Rosenbrock-6D has a true **local** minimum near (-1, 1, ..., 1), f ≈ 3.97",
            f"AAM and SEC-AAM: every start ends at a real minimum - 0 divergences",
            f"Momentum diverged on {r6['Momentum'][2]}/30 starts, Nesterov on {r6['Nesterov'][2]}/30",
            "Lesson: checking *where* a run ends matters, not just 'success / fail'"],
        x=8.75, y=1.5, w=4.2, size=16)

# 17 LR sensitivity
s = new_slide("Learning-Rate Sensitivity")
image(s, "lr_sensitivity", 0.5, 1.45, w=W - 1.0)
rob = A["robust_c_count"]
bullets(s, [f"Number of c values (out of 13) with ≥ 90 % solved on Rosenbrock-6D:  SEC-AAM {rob['Rosenbrock-6D']['SEC-AAM (LLM r2)']},  "
            f"Nesterov {rob['Rosenbrock-6D']['Nesterov']},  Momentum {rob['Rosenbrock-6D']['Momentum']},  GD {rob['Rosenbrock-6D']['GD']}",
            "SEC-AAM's self-tuning step makes the learning-rate choice almost irrelevant - the biggest practical win"],
        y=4.95, h=2.0, size=18)

# 18 Ablation
s = new_slide("Ablation: Is the Adaptive β Really the Reason?")
image(s, "ablation", 0.6, 1.4, w=8.2)
bullets(s, ["Same rule, same β_{max} = 0.99 and η - only the cosine-based adaptation removed",
            "Without adaptation: 7 - 67× slower, and fails on most Rosenbrock starts (33 % / 43 % solved)",
            "So the gain comes from the LLM's idea, not just from 'more momentum'",
            "Caveat: tuned plain momentum (β = 0.5) is the fair baseline - see results"],
        x=9.0, y=1.5, w=3.95, size=16)

# 19 Statistics
_full = []
rows = [["Held-out function", "Best baseline", "SEC-AAM ÷ best  [95 % CI]", "Verdict"]]
for fn, d in p.items():
    c = d["SEC-AAM (LLM r2)"]
    verdict = "faster" if c["ci95"][1] < 1 else ("slower" if c["ci95"][0] > 1 else "tie")
    rows.append([fn.replace(" (k=1000)", ""), d["best_baseline"], f"{c['ratio']:.2f}  [{c['ci95'][0]:.2f}, {c['ci95'][1]:.2f}]", verdict])
    _full.append(fn + ": " + ", ".join(f"{m} {d[m]['ratio']:.2f} [{d[m]['ci95'][0]:.2f}, {d[m]['ci95'][1]:.2f}]"
                                       for m in ["AAM (LLM)", "SEC (LLM)", "SAPS (LLM)"]))
s = new_slide("Statistical Comparison vs. Best Classic Baseline")
table(s, rows, 0.6, 1.6, W - 1.2, col_w=[3.6, 2.4, 4.33, 1.8], size=20, h_row=0.85)
bullets(s, ["Below 1 = faster. CI = likely range, from resampling the 30 starts 5,000 times"], y=6.1, h=1.0, size=22)

# 19b Same prompt, three AIs
OL = json.load(open("../results/other_llms.json"))
s = new_slide("Same Prompt, Three AIs")
table(s, [["AI", "Rule 1", "Rule 2", "Rule 3", "Named prior work"],
          ["Claude", "Secant step (= BB)", "Cosine-gated momentum (AAM)", "Per-coordinate steps (≈ Rprop)", "None"],
          ["ChatGPT", "BB step", "Nesterov + restart (sign error)", "RMSProp-style scaling", "All 3"],
          ["Gemini", "BB step + momentum", "Cosine-gated momentum", "Diagonal secant scaling", "BB only"]],
      0.6, 1.5, W - 1.2, col_w=[1.5, 2.6, 3.4, 2.9, 1.73], size=18, h_row=0.85, bold_first_col=True)
bullets(s, ["All three AIs proposed a secant (Barzilai-Borwein) step size",
            "Claude and Gemini **independently** proposed cosine-gated momentum"],
        y=5.0, h=1.9, size=24, gap=14, mid=True)

# 19c Other AIs on the held-out set
_fn = ["Rotated Quadratic-10D (k=1000)", "Rosenbrock-6D", "Himmelblau-2D", "Logistic-Reg-10D"]
def _cell(d):
    return f"{d['ratio']:.2f}" if d["success"] >= 0.9 else f"{d['success']:.0%} solved"
_rows = [["Rule (same protocol)", "Quad-10D", "Rosen-6D", "Himmelblau", "Logistic"]]
for nm, lab in [("ChatGPT: Nesterov + restart", "ChatGPT: restart, as written"),
                ("ChatGPT: Nesterov + restart (sign fixed)", "ChatGPT: restart, sign fixed"),
                ("ChatGPT: RMSProp-style scaling", "ChatGPT: RMSProp-style"),
                ("Gemini: BB step + momentum", "Gemini: BB + momentum"),
                ("Gemini: cosine-gated momentum", "Gemini: cosine-gated"),
                ("Gemini: diagonal secant scaling", "Gemini: diagonal secant")]:
    _rows.append([lab] + [_cell(OL["test"][f][nm]) for f in _fn])
_rows.append(["Claude: SEC-AAM"] + [_cell({"ratio": A["paired"][f]["SEC-AAM (LLM r2)"]["ratio"],
                                            "success": T[f]["SEC-AAM (LLM r2)"]["success"]}) for f in _fn])
s = new_slide("Other AIs' Rules on the Held-Out Functions")
table(s, _rows, 0.6, 1.45, W - 1.2, col_w=[4.33, 1.95, 1.95, 1.95, 1.95], size=18, h_row=0.62, bold_first_col=True)
caption(s, "Median iterations ÷ best classic baseline (30 starts; below 1 = faster). \"x % solved\" if under 90 % of starts converged.",
        0.6, 6.55, W - 1.2, 15)

# 19d Stronger baseline
_vs = OL["secaam_vs_restart"]
s = new_slide("A Stronger Baseline Changes the Verdict")
bullets(s, ["ChatGPT's restart rule, sign fixed = **Nesterov + adaptive restart (2015)**",
            "It was not one of the original baselines",
            "It beats Claude's SEC-AAM on **3 of 4** held-out functions"],
        y=1.4, h=2.4, size=24, gap=12)
table(s, [["Held-out function", "SEC-AAM ÷ restart  [95 % CI]", "Faster method"]] +
         [[f.replace(" (k=1000)", ""), f"{_vs[f]['ratio']:.2f}  [{_vs[f]['ci95'][0]:.2f}, {_vs[f]['ci95'][1]:.2f}]",
           "SEC-AAM" if _vs[f]["ci95"][1] < 1 else ("restart" if _vs[f]["ci95"][0] > 1 else "tie")] for f in _fn],
      0.6, 3.95, W - 1.2, col_w=[4.2, 4.93, 3.0], size=20, h_row=0.58)

# 20a Novelty table
s = new_slide("Novelty Check: Old Ideas or New?")
table(s, [["Rule", "Closest prior work", "Verdict"],
          ["SEC", "Barzilai-Borwein step (1988)", "Rediscovered: same formula"],
          ["SAPS", "Delta-bar-delta (1988), Rprop (1993)", "Rediscovered: almost the same"],
          ["AAM", "Adaptive restart (2015): β reset to 0", "Variant: β scaled smoothly"],
          ["SEC-AAM", "BB step + momentum + safeguard", "New combination of known parts"]],
      0.6, 1.6, W - 1.2, col_w=[2.0, 5.3, W - 1.2 - 7.3], size=22, h_row=0.85, bold_first_col=True)
bullets(s, ["The AI never cited prior work: novelty had to be checked by hand"], y=6.15, h=0.9, size=22)

# 20 Right and wrong
s = new_slide("What the AI Got Right - and Wrong")
bullets(s, ["**Right:** sensible, cheap rules aimed at real failure modes",
            "**Right:** round 2 combined the best ideas into the most reliable of the original methods",
            "**Wrong:** 2 of 3 rules were old methods presented as new (SEC = Barzilai-Borwein, SAPS ≈ Rprop)",
            "**Wrong:** predicted SAPS would help; it diverged on 27/30 Rosenbrock-6D starts"],
        y=1.5, h=5.4, size=28, gap=32, mid=True)

# 20c Difficulties
s = new_slide("Difficulties Along the Way")
bullets(s, ["**Learning rates didn't transfer** between functions → η = c/L",
            "**SEC fast but erratic** on Rosenbrock → fed back to the LLM → SEC-AAM",
            "**\"Failures\" on Rosenbrock-6D** were a real local minimum → checked where runs end",
            "**ChatGPT's rule had a sign error** → tested as written and corrected",
            "**SEC-AAM bent the rules** by using f(x) → reported openly"],
        y=1.5, h=5.4, size=26, gap=26, mid=True)

# 21 Limitations
s = new_slide("Limitations")
bullets(s, ["Small deterministic functions (≤ 10-D); no noisy mini-batch gradients",
            "No Adam or Lion baselines",
            "ChatGPT and Gemini got round 1 only, one run each; Claude also helped write the code",
            "η = c/L uses the true curvature L, which would need estimating in practice"],
        y=1.5, h=5.4, size=30, gap=36, mid=True)

# 22 Conclusion
s = new_slide("Conclusion and Future Work")
bullets(s, ["**Against classic methods, yes:** SEC-AAM was 2.3 - 4× faster than GD, momentum and Nesterov on the two hard functions",
            "**But a known method wins:** Nesterov + adaptive restart (2015) beat it on 3 of 4 functions",
            "Three AIs: good **idea generators**, poor **judges** (old ideas, a sign error, failed predictions)",
            "**Next:** noisy gradients, Adam and Lion, more rounds with each AI, a convergence proof for AAM"],
        y=1.5, h=5.4, size=26, gap=26, mid=True)

# 23 References
s = new_slide("References")
bullets(s, ["Chen, X. et al. (2023). Symbolic Discovery of Optimization Algorithms. NeurIPS 2023.",
            "Barzilai, J. and Borwein, J. M. (1988). Two-point step size gradient methods. IMA J. Numerical Analysis, 8(1).",
            "Jacobs, R. A. (1988). Increased rates of convergence through learning rate adaptation. Neural Networks, 1(4).",
            "Riedmiller, M. and Braun, H. (1993). A direct adaptive method for faster backpropagation learning: the RPROP algorithm. IEEE ICNN.",
            "O'Donoghue, B. and Candès, E. (2015). Adaptive restart for accelerated gradient schemes. Foundations of Computational Mathematics, 15.",
            "Polyak, B. T. (1964). Some methods of speeding up the convergence of iteration methods. USSR Comp. Math. and Math. Physics.",
            "Tieleman, T. and Hinton, G. (2012). Lecture 6.5, RMSProp. Neural Networks for Machine Learning (Coursera).",
            "Nesterov, Y. (1983). A method for solving the convex programming problem with convergence rate O(1/k²). Soviet Math. Doklady.",
            "Code, prompts and results: code/ folder (README.md, llm_log.md, llm_log_other_models.md)"],
        size=17, gap=8)

# Backup A: fairness
s = new_slide("Backup: Was the Comparison Fair?")
bullets(s, ["**Same budget:** 13 learning-rate constants (+ 3 β values) for every method",
            "**Same score** on the same tuning functions; held-out set run once",
            "**Tuned baselines:** momentum chose β = 0.5, Nesterov β = 0.9",
            "**Rule bend:** SEC-AAM reads f(x), which is computed anyway"],
        y=1.5, h=5.4, size=28, gap=32, mid=True)

# Backup B: theory gap
s = new_slide("Backup: Momentum vs. Its Theoretical Rate")
bullets(s, ["At the optimal η and β the 2×2 iteration matrix has a repeated eigenvalue",
            "Then error ≈ t·ρ^{t}, not ρ^{t}: slightly slower over a finite run",
            "Gap shrinks as κ grows: about 7 % at κ = 10, 0.5 % at κ = 1000",
            "Gradient descent matches its formula almost exactly"],
        y=1.5, h=5.4, size=28, gap=32, mid=True)

# Backup divider
s = new_slide("Backup Slides")
bullets(s, ["Extra detail for questions; not part of the main talk"], y=1.5, h=5.4, size=28, mid=True)

# Move detail slides behind References, as backup
_BACKUP = ["Prompt Design: Making the AI's Ideas Testable", "Why It Works: Paths on the Rosenbrock Valley",
           "A Closer Look: Failures That Were Not Failures", "Learning-Rate Sensitivity",
           "Ablation: Is the Adaptive β Really the Reason?", "Other AIs' Rules on the Held-Out Functions",
           "What the AI Got Right - and Wrong"]
_LATE = ["Backup Slides"] + _BACKUP + ["Backup: Was the Comparison Fair?", "Backup: Momentum vs. Its Theoretical Rate"]
def _title_run(sl):
    for sh in sl.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip():
            return sh.text_frame.paragraphs[0].runs[0]
_lst = prs.slides._sldIdLst
_ids = list(_lst)
_by_title = {}
for _sid, _sl in zip(_ids, prs.slides):
    _by_title[_title_run(_sl).text] = (_sid, _sl)
_SHORT = {"Prompt Design: Making the AI's Ideas Testable": "Prompt Design",
          "Why It Works: Paths on the Rosenbrock Valley": "Paths on the Rosenbrock Valley",
          "A Closer Look: Failures That Were Not Failures": "Local Minima, Not Failures",
          "Learning-Rate Sensitivity": "Learning-Rate Sensitivity",
          "Ablation: Is the Adaptive β Really the Reason?": "Is the Adaptive β the Reason?",
          "Other AIs' Rules on the Held-Out Functions": "Other AIs' Rules, Full Results",
          "What the AI Got Right - and Wrong": "What the AI Got Right and Wrong"}
for _ti in _BACKUP:
    _title_run(_by_title[_ti][1]).text = "Backup: " + _SHORT[_ti]
_late_ids = [_by_title[_ti][0] for _ti in _LATE]
for _sid in _late_ids:
    _lst.remove(_sid)
for _sid in _late_ids:
    _lst.append(_sid)

if NOTES:
    prs.save(OUT_NOTES)
    print("saved", OUT_NOTES, len(prs.slides), "slides, with speaker notes")
for _sl in prs.slides:                      # the public copy never carries notes
    if _sl.has_notes_slide:
        _sl.notes_slide.notes_text_frame.text = ""
prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides, no speaker notes")
