
import html, re, sys
import markdown

src = open(sys.argv[1], encoding="utf-8").read()
src = re.sub(r"\A# .*\n", "", src)
src = src[src.index("\n## "):]
body = markdown.markdown(src, extensions=["tables", "fenced_code"])
toc, n = [], 0

def number(m):
    global n
    title = re.sub(r"<[^>]+>", "", m.group(1))
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    toc.append((n, slug, title))
    out = f'<section id="{slug}"><div class="kicker"><span>{n:02d}</span>{html.escape(title).upper()}</div><h2>{m.group(1)}</h2>'
    n += 1
    return ("</section>" if n > 1 else "") + out

body = re.sub(r"<h2>(.*?)</h2>", number, body) + "</section>"
body = body.replace("<table>", '<div class="tbl"><table>').replace("</table>", "</table></div>")
nav = "".join(f'<a href="#{s}"><span>{i:02d}</span>{html.escape(t)}</a>' for i, s, t in toc)

brain = """<svg viewBox="0 0 400 420" class="brain" aria-label="Ink drawing of a brain writing notes into a store">
<g fill="none" stroke="#1c1914" stroke-linecap="round" stroke-linejoin="round">
<path stroke-width="7" d="M118 196c-34-4-52-34-38-62 9-20 30-28 48-24-2-30 26-52 54-44 14-26 52-30 72-10 26-12 58 4 62 32 30 2 48 32 38 58 20 16 20 48-2 64 4 30-24 52-52 46-10 24-44 32-64 16-22 18-58 12-70-12-30 4-54-22-48-50"/>
<path stroke-width="3.5" d="M150 120c8 18 2 32-14 40M190 104c-6 22 6 38 26 42M246 108c4 20-6 34-24 40M282 150c-18 4-30 18-26 36M128 196c18-6 34 2 40 18M176 180c4 22 22 32 42 28M232 196c18-4 32 6 36 22M170 246c12-14 30-16 44-6M236 250c-4-16 6-30 22-34"/>
<path stroke-width="5" d="M196 288c-2 30 2 58 14 82"/>
</g>
<g fill="#1c1914"><circle cx="70" cy="300" r="6"/><circle cx="54" cy="322" r="3"/><circle cx="330" cy="92" r="5"/><circle cx="352" cy="70" r="2.5"/><circle cx="96" cy="88" r="3"/></g>
<g fill="#b8321f"><path d="M262 132c14-8 30-4 34 8-12 2-22 8-26 18-10-6-14-18-8-26z"/><circle cx="300" cy="118" r="4"/><circle cx="314" cy="104" r="2.5"/></g>
<g fill="#f7efd9" stroke="#1c1914" stroke-width="3">
<rect x="250" y="300" width="46" height="34" transform="rotate(-8 273 317)"/><rect x="306" y="262" width="40" height="30" transform="rotate(6 326 277)"/>
<rect x="318" y="330" width="52" height="38" transform="rotate(-4 344 349)"/></g>
<g stroke="#1c1914" stroke-width="2"><path d="M258 314h28M258 322h20M312 274h24M324 344h34M324 352h26"/></g>
<path d="M214 300c26 2 36 10 40 20" stroke="#1c1914" stroke-width="2.5" stroke-dasharray="4 6" fill="none"/>
</svg>"""

hero = f"""
<header class="hero" id="opening">
  <div class="hero-text">
    <div class="rule"><span>WHITE CIRCLE HALO COMPETITION</span><span>CASE 02 / FT-MISTRAL</span></div>
    <h1>Teaching <em>Ministral-3-8B</em><br>to keep an agent's memory.</h1>
    <p class="lede">Each session becomes structured operations on an append-only SQLite store: facts that keep their
    history, short-lived states that expire, and no secrets.</p>
    <div class="strip"><span><b>24</b> held-out worlds</span><span><b>3</b> eval seeds</span><span><b>1</b> H200</span><span><b>34</b> min of training</span></div>
  </div>
  <figure class="plate">
    <div class="tag">Every session.<br>Written down.</div>
    {brain}
    <div class="burst"><b>0.945</b><span>END TO END</span></div>
    <figcaption>INK · MEMORY · RECALL</figcaption>
  </figure>
</header>
<div class="ledger">
  <div><small>BASE MINISTRAL-3-8B</small><b>0.361</b><span>end-to-end accuracy</span></div>
  <div class="arrow">&rarr;</div>
  <div><small>SATORU V2</small><b>0.945</b><span>end-to-end accuracy</span></div>
  <div class="shade"><small>PLANTED SECRETS STORED</small><b>0 / 48</b><span>failed writes 71.9% &rarr; 2.2%</span></div>
</div>
<p class="meta">Team lead: @mr-jones123 · Track ft-mistral · base Ministral-3-8B ·
<a href="https://huggingface.co/go-geta/satoru-ministral3-8b-v2-lora">model (v2)</a> ·
<a href="https://huggingface.co/datasets/go-geta/satoru-memory-data-v2">data</a> ·
<a href="https://huggingface.co/the-Xy/satoru-ministral3-8b-lora">v1 model</a> ·
<a href="https://huggingface.co/spaces/go-geta/satoru-demo">demo</a> ·
<a href="https://github.com/mr-jones123/halo/tree/post-training/memory-ministral3-8b">code</a></p>
"""

css = """
@import url('https://fonts.googleapis.com/css2?family=Courier+Prime:wght@400;700&family=Newsreader:opsz,wght@6..72,400;6..72,500&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root{--paper:#efe2bf;--card:#f8efd8;--ink:#1c1914;--muted:#6f6552;--rule:#1c1914;--red:#b8321f;--shade:#e6dcc2}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--paper);color:var(--ink);font:18px/1.62 "Newsreader",Georgia,serif;
  background-image:radial-gradient(rgba(60,40,10,.07) 1px,transparent 1px);background-size:5px 5px}
a{color:var(--red);text-decoration:none;border-bottom:1px solid rgba(184,50,31,.35)}
.page{display:grid;grid-template-columns:230px minmax(0,1fr);gap:56px;max-width:1280px;margin:0 auto;padding:40px 36px 120px}
aside{position:sticky;top:28px;align-self:start;height:calc(100vh - 56px);display:flex;flex-direction:column}
.brand{border-top:3px solid var(--ink);padding-top:18px;display:flex;gap:12px;align-items:center}
.brand .mark{width:44px;height:44px;border:2px solid var(--red);display:grid;place-items:center;font:700 26px "Courier Prime",monospace;color:var(--red);box-shadow:3px 3px 0 var(--red)}
.brand b{font:700 19px/1.1 "Courier Prime",monospace;display:block}
.brand small,.vol{font:11px "IBM Plex Mono",monospace;letter-spacing:.08em;color:var(--muted)}
.vol{display:block;margin:14px 0 18px;padding-bottom:12px;border-bottom:1px solid rgba(28,25,20,.25)}
nav a{display:flex;gap:12px;color:var(--ink);border:0;font-size:15px;padding:4px 0}
nav a span{font:12px "IBM Plex Mono",monospace;color:var(--muted);padding-top:3px}
nav a:hover,nav a.on{color:var(--red)}
.gh{margin-top:20px;border:2px solid var(--ink);box-shadow:4px 4px 0 var(--ink);padding:12px 14px;background:var(--card);font:13px "IBM Plex Mono",monospace;color:var(--ink);display:flex;justify-content:space-between}
.hero{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:40px;align-items:start}
.rule{display:flex;justify-content:space-between;border-top:2px solid var(--ink);border-bottom:1px solid var(--ink);padding:8px 0;font:12px "IBM Plex Mono",monospace;letter-spacing:.1em;margin:18px 0 34px}
h1{font:700 50px/1.06 "Courier Prime",monospace;letter-spacing:-.02em;margin:0 0 24px}
h1 em{white-space:nowrap}
h1 em{font-style:normal;color:var(--red)}
.lede{font-size:21px;color:#3a342a;max-width:560px;margin:0 0 26px}
.strip{display:flex;flex-wrap:wrap;gap:10px 22px;border-top:1px dashed rgba(28,25,20,.4);padding-top:14px;font:12px "IBM Plex Mono",monospace;letter-spacing:.06em;color:var(--muted);text-transform:uppercase}
.strip b{color:var(--ink);font-size:17px;margin-right:6px}
.plate{position:relative;margin:0;border:3px solid var(--ink);background:var(--card);padding:30px 22px 40px;box-shadow:8px 8px 0 var(--ink)}
.plate .brain{width:100%;height:auto;display:block}
.plate .tag{position:absolute;top:18px;left:-14px;background:#fffaf0;border:2px solid var(--ink);padding:6px 12px;font:15px/1.2 "Courier Prime",monospace;transform:rotate(-4deg);box-shadow:3px 3px 0 var(--ink)}
.plate .burst{position:absolute;left:-26px;bottom:40px;background:var(--ink);color:var(--card);padding:14px 20px;transform:rotate(-8deg);clip-path:polygon(4% 0,96% 6%,100% 52%,92% 100%,6% 94%,0 46%)}
.plate .burst b{font:700 44px/1 "Courier Prime",monospace;display:block}
.plate .burst span{font:12px "IBM Plex Mono",monospace;letter-spacing:.12em}
.plate figcaption{position:absolute;right:-1px;top:50%;writing-mode:vertical-rl;font:11px "IBM Plex Mono",monospace;letter-spacing:.2em;background:#fffaf0;border:1px solid var(--ink);padding:8px 3px}
.ledger{display:grid;grid-template-columns:1fr auto 1fr 1fr;border:3px solid var(--ink);box-shadow:8px 8px 0 var(--ink);background:var(--card);margin:52px 0 22px}
.ledger>div{padding:20px 24px;border-right:1px solid var(--ink)}
.ledger>div:last-child{border-right:0}
.ledger .shade{background:var(--shade)}
.ledger .arrow{display:grid;place-items:center;font-size:34px;color:var(--red);padding:0 18px}
.ledger small{font:11px "IBM Plex Mono",monospace;letter-spacing:.12em;color:var(--muted);display:block}
.ledger b{font:700 46px/1.15 "Courier Prime",monospace;display:block}
.ledger span{font-size:14px;color:var(--muted)}
.meta{font:13px "IBM Plex Mono",monospace;color:var(--muted);margin:0 0 30px}
section{margin-top:70px;max-width:820px}
.kicker{display:flex;gap:14px;align-items:baseline;font:12px "IBM Plex Mono",monospace;letter-spacing:.16em;color:var(--red)}
.kicker span{font:700 34px "Courier Prime",monospace;color:var(--ink);letter-spacing:0}
h2{font:700 36px/1.15 "Courier Prime",monospace;margin:4px 0 18px;padding-bottom:14px;border-bottom:2px solid var(--ink)}
h3{font:500 13px "IBM Plex Mono",monospace;letter-spacing:.14em;text-transform:uppercase;color:var(--red);margin:34px 0 8px}
p,li{color:#2c271f}
strong{color:var(--ink)}
code{font:14px "IBM Plex Mono",monospace;background:rgba(28,25,20,.08);padding:1px 5px}
pre{background:var(--ink);color:#f3e8cc;padding:16px 18px;overflow-x:auto;box-shadow:6px 6px 0 var(--red);border:0}
pre code{background:none;color:inherit;padding:0}
.tbl{overflow-x:auto;margin:18px 0 8px;border:2px solid var(--ink);box-shadow:6px 6px 0 var(--ink);background:var(--card)}
table{border-collapse:collapse;width:100%;font-size:15.5px}
th{font:500 11.5px "IBM Plex Mono",monospace;letter-spacing:.08em;text-transform:uppercase;text-align:left;background:var(--ink);color:var(--card);padding:9px 12px}
td{padding:8px 12px;border-top:1px solid rgba(28,25,20,.22);vertical-align:top}
td:not(:first-child){font:14.5px "IBM Plex Mono",monospace}
tr:hover td{background:rgba(184,50,31,.06)}
blockquote{border-left:4px solid var(--red);margin:18px 0;padding:4px 18px;background:var(--card)}
@media(max-width:980px){.page{grid-template-columns:1fr}aside{position:static;height:auto}nav{display:none}.hero{grid-template-columns:1fr}h1{font-size:44px}.ledger{grid-template-columns:1fr}.ledger .arrow{display:none}.ledger>div{border-right:0;border-bottom:1px solid var(--ink)}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
"""
js = """
const links=[...document.querySelectorAll('nav a')];const secs=links.map(a=>document.querySelector(a.getAttribute('href')));
const io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){links.forEach(l=>l.classList.toggle('on',l.getAttribute('href')==='#'+e.target.id))}}),{rootMargin:'-40% 0px -55% 0px'});
secs.forEach(s=>s&&io.observe(s));
"""
print(f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Satoru field notes</title><style>{css}</style></head><body><div class="page">
<aside><div class="brand"><div class="mark">S</div><div><b>Satoru field notes</b><small>THE MEMORY MANUSCRIPT</small></div></div>
<span class="vol">POST-TRAINING MANUSCRIPT · VOL. 02</span>
<nav>{nav}</nav>
<a class="gh" href="https://github.com/mr-jones123/halo/tree/post-training/memory-ministral3-8b"><span>Open the manuscript's code</span><span>GitHub ↗</span></a></aside>
<main>{hero}{body}</main></div><script>{js}</script></body></html>""")
