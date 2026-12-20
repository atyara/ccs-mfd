r"""HTML frame of the result page of the experiments of 2026-12-10 (used by tools/export_x.py).

Look and viewer are those of the earlier result pages: the style sheet and the script part with
the WebGL viewer, the run picker and the charts are taken from viz_rest/index.html as they are
(between the markers below), so the pages stay sister pages. Only the bead colours and the
per-section calls are written here.

page(head, plan_rows, sections, footer_html) -> str
  head: dict(title, search, h1, lede, kpis=[(value, label)], jump=[(anchor, label)])
  plan_rows: (anchor, name, known, model, verdict key)
  sections: dicts with id, sec, h2, body (HTML), stage ((html, js) from stage() or None), js (script text)
"""
import html
import json
import os

SRC = os.path.join(os.path.dirname(__file__), "..", "viz_rest", "index.html")
VERDICT = {"ok": "gezeigt", "part": "teilweise", "dev": "nicht gezeigt", "run": "läuft noch"}

EXTRA_CSS = """
table.plan td:nth-child(2){width:20%}
table.plan td:nth-child(3),table.plan td:nth-child(4){width:30%}
.band p.cap{max-width:none}
"""

# colours of the bead codes written by tools/x_snaps.py
COLOURS_JS = """
COL.x = c => ({1: K.green, 2: K.brown, 3: K.yellow, 4: '#5fbf9a', 8: K.orange, 9: K.red, 10: K.blue, 16: K.cyan, 17: K.purple, 20: '#5d6b73', 24: K.white, 25: K.yellow, 26: K.sm, 28: '#6f8597', 29: '#72b6e3'})[c] || K.grey;
function xview(id, o, items) {
  const root = $(id), V = viewer(root, Object.assign({col: COL.x, fit: 0.6, barNm: 5, slab: 2.5, slabDefault: true, dt: 450, playLabel: '▶ Abspielen'}, o));
  const P = runPicker(V, root.querySelector('[data-r=runs]'), items, async (it, prog) => {
    const S = await fetchJSON('data/' + it.file + '.json', prog), fr = S[it.part || 'snaps'];
    return {key: it.key, frames: fr.map(decode), start: it.start, hud: i => [it.label + ' · ' + (it.steps ? 'Schritt ' + fr[i].step : fmt(fr[i].t_us, 2) + ' µs'), it.note || '']};
  });
  if (items.length) whenNear(root, () => P.init(items[0])); else root.querySelector('[data-r=load]').textContent = 'Keine Läufe vorhanden.';
}
"""

LEG = {1: ("#3aa548", "Kette"), 2: ("#9a6b3f", "Öl (Dodecan)"), 3: ("#f0c419", "Kette des Detergens"), 4: ("#5fbf9a", "Kette, Vesikel"), 8: ("#ef8a1f", "polar, ungeladen"),
       9: ("#d7263d", "anionisch"), 10: ("#3563d6", "kationisch"), 16: ("#2fb9dc", "Na⁺ (hydratisiert)"), 17: ("#8e5bd6", "Cl⁻ (hydratisiert)"), 20: ("#5d6b73", "Oberfläche"),
       28: ("#6f8597", "Füllung des Vesikels (Wasser, jedes dritte Bead)"), 29: ("#72b6e3", "Wasser"),
       24: ("#eef2f4", "Peptid: Rückgrat"), 25: ("#f0c419", "Peptid: hydrophobe Seitenkette"), 26: ("#5b7bd6", "Peptid: Lysin")}


def esc(s):
    return html.escape(str(s), quote=True)


def template():
    t = open(SRC, encoding="utf-8").read()
    css = t[t.index("<style>") + 7:t.index("</style>")]
    a, b = t.index("const $ = id =>"), t.index("const D = {};")
    return css, t[a:b]


def table(head, rows, num_cols=(), cls="full", ident=None):
    th = "".join('<th%s>%s</th>' % (' class="num"' if i in num_cols else "", h) for i, h in enumerate(head))
    body = "".join("<tr>" + "".join('<td%s>%s</td>' % (' class="num"' if i in num_cols else "", c) for i, c in enumerate(r)) + "</tr>" for r in rows)
    return '<div class="tablewrap"><table class="%s"%s><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>' % (cls, ' id="%s"' % ident if ident else "", th, body)


def chip(key):
    return '<span class="chip %s">%s</span>' % (key, VERDICT[key])


def key(items):
    """items: (colour, label) or (colour, label, 'd' for dashed)."""
    return '<div class="key">' + "".join('<span><i%s style="--c:%s"></i>%s</span>' % (' class="%s"' % it[2] if len(it) > 2 else "", it[0], it[1]) for it in items) + "</div>"


def fig(ident, title=None, keys=None):
    return "<div>%s%s<div class=\"fig\" id=\"%s\"></div></div>" % ("<h3>%s</h3>" % title if title else "", key(keys) if keys else "", ident)


def chart_js(ident, series, xl, yl, x=None, y=None, **opt):
    """series: dicts with pts [[x, y], ...], c (colour), optional name, dash."""
    xs = [p[0] for s in series for p in s["pts"]]
    ys = [p[1] for s in series for p in s["pts"] if p[1] is not None]
    if not xs:
        return ""
    o = dict(x=x or [min(0, min(xs)), max(xs)], y=y or [min(0, min(ys)), max(ys) * 1.08 if max(ys) > 0 else 1], xl=xl, yl=yl, series=series)
    o.update(opt)
    return "chart($('%s'), %s);\n" % (ident, json.dumps(o, ensure_ascii=False, separators=(",", ":")))


def stage(ident, label, items, codes, note, hide=(), bar_nm=5, below=None, opts=None):
    """items: dicts key, label, file, optional part, note, start. hide: (mask, label). Returns (html, js)."""
    hb = "".join('<button data-hide="%d" aria-pressed="true">%s</button>' % (m, esc(t)) for m, t in hide)
    bl = '<button data-act="below">%s</button>' % esc(below) if below else ""
    leg = "".join('<span style="--c:%s">%s</span>' % (LEG[c] if not isinstance(c, tuple) else (LEG[c[0]][0], esc(c[1]))) for c in codes)
    h = ('<div class="stageband" id="%s"><div class="runs" data-r="runs"></div>'
         '<div class="stage"><canvas data-r="gl" aria-label="%s; ziehen zum Drehen, Strg + Mausrad zum Zoomen"></canvas>'
         '<div class="hud"><b data-r="t"></b><br><span data-r="s"></span></div>'
         '<div class="scale"><i data-r="bar" style="width:60px"></i><span>%d nm</span></div>'
         '<div class="load" data-r="load">Lade Simulationsdaten …</div></div>'
         '<div class="ctl"><button data-act="play" aria-pressed="false" hidden>▶ Abspielen</button><input data-act="slider" type="range" min="0" max="0" value="0" step="1" aria-label="Zeitpunkt" hidden>'
         '<button data-act="slab" aria-pressed="true">Schnitt</button>%s%s<button data-act="reset">Ansicht zurücksetzen</button></div>'
         '<div class="legend">%s<span>%s</span></div></div>') % (ident, esc(label), bar_nm, hb, bl, leg, note)
    o = dict(barNm=bar_nm)
    o.update(opts or {})
    js = "xview('%s', %s, %s);\n" % (ident, json.dumps(o), json.dumps(items, ensure_ascii=False, separators=(",", ":")))
    return h, js


def page(head, plan_rows, sections, footer_html):
    css, core = template()
    kp = "".join('<div class="kpi"><b>%s</b><span>%s</span></div>' % (v, l) for v, l in head["kpis"])
    jump = " · ".join('<a href="#%s">%s</a>' % (a, esc(l)) for a, l in head["jump"])
    plan = table(["", "Experiment", "Bekannt aus dem Labor", "Im Modell", "Urteil"],
                 [('<a href="#%s">%s</a>' % (a, a[1:]), esc(n), k, m, chip(v)) for a, n, k, m, v in plan_rows], cls="plan")
    body, js = [], []
    for s in sections:
        st = s.get("stage")
        body.append('<section id="%s" class="band rule" aria-labelledby="%s-h"><div class="wrap"><p class="sec">%s</p><h2 id="%s-h">%s</h2>%s</div>%s</section>' % (
            s["id"], s["id"], s["sec"], s["id"], s["h2"], s["body"], st[0] if st else ""))
        js.append("try {\n%s%s} catch (e) { console.error('%s', e); }\n" % (s.get("js", ""), st[1] if st else "", s["id"]))
    return ('<!DOCTYPE html>\n<html lang="de">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<title>%s</title>\n<meta name="description" content="%s">\n'
            '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
            '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Source+Serif+4:opsz,wght@8..60,600&display=swap" rel="stylesheet">\n'
            '<style>%s%s</style>\n</head>\n<body>\n'
            '<header class="band"><div class="wrap">\n<h1>%s</h1>\n<p class="lede">%s</p>\n<div class="kpis">%s</div>\n<p class="jump">Springen zu: %s</p>\n</div></header>\n'
            '<section id="plan" class="band rule"><div class="wrap"><h2>Sechs Experimente: was man aus dem Labor kennt und was das Modell zeigt</h2>'
            '<p>Eine Zeile pro Experiment. Grün: die Erscheinung tritt im Modell auf. Gelb: ein Teil davon. Rot: sie tritt nicht auf.</p>%s</div></section>\n'
            '%s\n<footer class="band rule"><div class="wrap">%s</div></footer>\n'
            '<script>\n{\n%s%s\n%s\ndocument.querySelectorAll(\'.wrap, .runs\').forEach(subs);\n}\n</script>\n</body>\n</html>\n') % (
        esc(head["title"]), esc(head["search"]), css, EXTRA_CSS, head["h1"], head["lede"], kp, jump, plan, "\n".join(body), footer_html, core, COLOURS_JS, "".join(js))
