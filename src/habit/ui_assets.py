"""Offline assets for the local Habit arena and its standalone release scorecard."""

import html
import json
import math
from pathlib import Path
from typing import Any

__all__ = ["render_arena_ui_html", "render_release_scorecard_svg"]


def render_arena_ui_html(initial_bootstrap_json: str = '{}') -> str:
    """Embed data as inert JSON, even when a session contains markup or JavaScript."""
    try:
        data = json.loads(initial_bootstrap_json)
        payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError, RecursionError):
        payload = "{}"
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return _PAGE.replace("__BOOTSTRAP_JSON__", payload, 1)


def _xml(value: Any) -> str:
    # XML 1.0 disallows some characters that are valid in JSON strings.
    clean = "".join(
        c for c in str(value)
        if c in "\t\n\r" or " " <= c <= "\ud7ff" or "\ue000" <= c <= "\ufffd" or ord(c) >= 65536
    )
    return html.escape(clean, quote=True).replace("\u2014", "&#8212;")


def _number(value: Any) -> float | None:
    try:
        n = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return n if math.isfinite(n) else None


def _rate(value: Any) -> float | None:
    n = _number(value)
    return n if n is not None and 0 <= n <= 1 else None


def _percent(rate: float | None) -> str:
    return f"{rate:.1%}" if rate is not None else "n/a"


def _dollars(cost: float | None) -> str:
    if cost is None or cost < 0:
        return "n/a"
    if 0 < cost < 0.0001:
        return "<$0.0001"
    if cost >= 1:
        return f"${cost:,.2f}"
    return f"${cost:.4f}".rstrip("0").ljust(5, "0")


def _cost(cell: dict[str, Any]) -> float | None:
    value = _number(cell.get("cost_per_verified_pass_usd"))
    return value if value is not None and value >= 0 else None


def _seconds(cell: dict[str, Any]) -> float | None:
    ms = _number(cell.get("median_latency_ms"))
    return ms / 1000 if ms is not None and ms >= 0 else None


def _frontier(cells: list[dict[str, Any]]) -> set[int]:
    """Mirror the arena's mean cost comparison when only raw metrics are supplied."""
    if any(isinstance(c.get("pareto_optimal"), bool) for c in cells):
        return {i for i, c in enumerate(cells) if c.get("pareto_optimal") is True}
    use_mean = any(_number(c.get("mean_cost_usd")) is not None for c in cells)
    points = []
    for i, cell in enumerate(cells):
        rate = _rate(cell.get("pass_at_1"))
        cost = _number(cell.get("mean_cost_usd")) if use_mean else _cost(cell)
        if rate is not None and cost is not None and cost >= 0 and cell.get("valid_trials") != 0:
            points.append((cost, -rate, i))
    frontier = set()
    best, last_cost = -1.0, None
    for cost, negative_rate, i in sorted(points):
        if -negative_rate > best or (-negative_rate == best and cost == last_cost):
            best, last_cost = -negative_rate, cost
            frontier.add(i)
    return frontier


_SKY = """
<defs>
  <radialGradient id="teal">
    <stop stop-color="#1d5c63" stop-opacity=".86"/>
    <stop offset="1" stop-color="#1d5c63" stop-opacity="0"/>
  </radialGradient>
  <radialGradient id="amber">
    <stop stop-color="#d8a46f" stop-opacity=".51"/>
    <stop offset="1" stop-color="#d8a46f" stop-opacity="0"/>
  </radialGradient>
  <filter id="grain" x="0" y="0" width="100%" height="100%">
    <feTurbulence type="fractalNoise" baseFrequency=".74" numOctaves="3" stitchTiles="stitch"/>
    <feColorMatrix type="saturate" values="0"/>
  </filter>
</defs>
<ellipse cx="1130" cy="-36" rx="840" ry="430" fill="url(#teal)"/>
<ellipse cx="1580" cy="-75" rx="535" ry="360" fill="url(#amber)"/>
<rect width="1600" height="900" filter="url(#grain)" opacity=".075"/>
"""

# Official compact mark from the rtrvr.ai brand kit (rtrvr-elephant.svg).
RTRVR_MARK = Path(__file__).with_name("rtrvr.svg").read_text(encoding="utf-8").strip()


def render_release_scorecard_svg(report: dict[str, Any], *, theme: str = 'obsidian') -> str:
    """Render one self-contained 16:9 card. Rates are fractions and wrapper tax is in points."""
    paper = theme == "paper"
    if paper:
        bg, ink, muted, rule = "#f3efe6", "#171715", "#5c5b54", "#ccc7bc"
        accent, good, warn, bar, track = "#ad3924", "#007447", "#9a4804", "#668895", "#dbd9d0"
    else:
        bg, ink, muted, rule = "#101214", "#fffdf8", "#b4c1c3", "#354043"
        accent, good, warn, bar, track = "#f4c38f", "#78e1b0", "#f5a88c", "#85bfc6", "#2c363a"
    title = str(report.get("suite_name") or "Model x Harness Arena")
    cells = [c for c in report.get("cells") or [] if isinstance(c, dict)]
    frontier = _frontier(cells)
    count = _number(report.get("task_count"))
    tasks = f"{int(count):,} task{'s' if count != 1 else ''}" if count is not None else ""
    calibrated = _number(report.get("v4v_calibrated_tasks"))
    sealed = report.get("v4v_sealed", report.get("sealed"))
    if sealed is None and calibrated is not None and count is not None:
        sealed = count > 0 and calibrated == count
    seal = "V4V sealed · n/a" if sealed is None else "V4V sealed" if sealed else "V4V unsealed"
    if not sealed and calibrated and count and calibrated < count:
        seal = f"{int(calibrated)}/{int(count)} V4V sealed"
    winner = next((i for i, cell in enumerate(cells) if cell.get("recommended_winner")), None)
    mark = RTRVR_MARK if paper else RTRVR_MARK.replace("#171717", ink)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900" '
        'role="img" aria-labelledby="title description" font-family="Helvetica Neue, Arial, sans-serif">',
        f'<title id="title">{_xml(title)}</title>',
        f'<desc id="description">{_xml(tasks)}. {seal}. Bars show Pass@1. '
        'Cost / Verified Pass in USD. Wrapper Overhead in percent. Median Time in seconds. OSS Tool Health.</desc>',
        f'<rect width="1600" height="900" fill="{bg}"/>',
        "" if paper else _SKY,
        f'<g transform="translate(72 53) scale(.25)">{mark}</g>',
    ]
    add = parts.append

    def glyph_width(char: str, mono: bool) -> float:
        if ord(char) > 255:
            return 1.05
        if mono:
            return .62
        if char in "WMmw@%":
            return 1.0
        return .78 if char.isupper() else .59

    def text(x: int, y: float, label: Any, size: float, color: str = ink, *,
             weight: int = 400, right: bool = False, mono: bool = False, width: int = 0) -> None:
        attrs = ' text-anchor="end"' if right else ""
        if mono:
            attrs += ' font-family="SFMono-Regular, Menlo, Consolas, Liberation Mono, monospace"'
        # Keep full identifiers in the SVG for tooltips and accessibility.
        value = " ".join(str(label).split())
        full = ""
        if width:
            units = sum(glyph_width(c, mono) for c in value)
            if units * size > width:
                size = max(size * .79, width / units)
                if units * size > width + 1:
                    full = f"<title>{_xml(value)}</title>"
                    limit = width / size - 1
                    used = 0.0
                    for index, char in enumerate(value):
                        used += glyph_width(char, mono)
                        if used > limit:
                            value = value[:index] + "…"
                            break
        add(f'<text x="{x}" y="{y:.2f}" font-size="{size:.2f}" font-weight="{weight}" '
            f'fill="{color}"{attrs}>{full}{_xml(value)}</text>')

    def line(y: float) -> None:
        add(f'<path d="M72 {y:.2f}H1528" stroke="{rule}"/>')

    text(116, 81, "Habit", 34, weight=700)
    text(234, 79, "Model x Harness Arena", 22, muted)
    text(1312, 78, tasks, 21, right=True, mono=True, width=360)
    add(f'<path d="M1344 56v26" stroke="{muted}" opacity=".6"/>')
    if sealed:
        add(f'<path d="M1373 68l6 6 12-14" fill="none" stroke="{good}" stroke-width="3"/>')
    text(1528, 78, seal, 22, right=True, weight=600, width=169)
    n = len(cells)
    compact = n > 9
    text(70, 166 if compact else 193, title, 56 if compact else 64, weight=700, width=1450)

    # Sparse reports have room for a separate summary of the column extrema.
    head = 238 if compact else 286
    if 0 < n <= 4:
        passes = [_rate(c.get("pass_at_1")) for c in cells]
        costs = [_cost(c) for c in cells]
        times = [_seconds(c) for c in cells]
        best = max((v for v in passes if v is not None), default=None)
        lowest = min((v for v in costs if v is not None), default=None)
        fastest = min((v for v in times if v is not None), default=None)
        for x, label, value in (
            (72, "Best Pass@1", _percent(best)),
            (576, "Lowest cost / verified pass", _dollars(lowest)),
            (1100, "Fastest median time", f"{fastest:.2f} s" if fastest is not None else "n/a"),
        ):
            text(x, 280, label, 21, muted)
            text(x, 352, value, 54, mono=True, width=414)
        head = {1:526, 2:484, 3:450, 4:420}[n]

    text(88, head, "Harness", 18, muted)
    text(272, head, "Model", 18, muted)
    for x, first, second in (
        (835, "", "Pass@1"), (959, "", "Pass^k"), (1140, "Cost /", "Verified Pass"),
        (1283, "Wrapper", "Overhead"), (1403, "Median", "Time"), (1520, "OSS Tool", "Health"),
    ):
        if first:
            text(x, head - 23, first, 18, muted, right=True)
        text(x, head, second, 18, muted, right=True)
    top = head + 20
    line(top)
    if not n:
        text(88, 452, "No trials reported", 32, muted)
    step = min(112, (782 - top) / max(1, n))
    font = min(22, step * .47)
    for i, c in enumerate(cells):
        y = top + step * i
        mid = y + step / 2
        base = mid + font * .34
        highlight = i in frontier or i == winner
        color = accent if highlight else ink
        if highlight:
            add(f'<rect x="72" y="{y:.2f}" width="1456" height="{step:.2f}" fill="{accent}" opacity=".075"/>')
            add(f'<path d="M72 {y:.2f}v{step:.2f}" stroke="{accent}" stroke-width="5"/>')
        if i == winner:
            add(f'<circle cx="52" cy="{mid:.2f}" r="{min(7, step / 4):.2f}" fill="{accent}"/>')
        text(88, base, c.get("harness") or "n/a", font, color, width=166, weight=600)
        text(272, base, c.get("model") or "n/a", min(font, 20), mono=True, width=320)
        rate = _rate(c.get("pass_at_1"))
        if rate is not None:
            h = min(12, step * .27)
            for length, fill in ((142, track), (142 * rate, accent if highlight else bar)):
                add(f'<rect x="612" y="{mid - h / 2:.2f}" width="{length:.2f}" height="{h:.2f}" '
                    f'rx="{h / 4:.2f}" fill="{fill}"/>')
        tax, seconds = _number(c.get("wrapper_tax_pct")), _seconds(c)
        health = c.get("oss_health_ok")
        for x, value, tint, width in (
            (835, _percent(rate), color, 78),
            (959, _percent(_rate(c.get("pass_hat_k"))), ink, 100),
            (1140, _dollars(_cost(c)), ink, 157),
            (1283, f"{tax:.1f}%" if tax is not None else "n/a", ink, 118),
            (1403, f"{seconds:.2f}s" if seconds is not None else "n/a", ink, 105),
            (1520, "n/a" if health is None else "OK" if health else "Review",
             muted if health is None else good if health else warn, 96),
        ):
            text(x, base, value, font, tint, mono=True, right=True, width=width)
        if i + 1 < n or y + step < 752:
            line(y + step)

    line(812)
    if frontier:
        add(f'<rect x="72" y="849" width="21" height="8" rx="2" fill="{accent}"/>')
        text(106, 860, "Pareto optimal", 20, accent, weight=600)
    k = _number(report.get("trials_k"))
    note = f"k = {int(k)} trials" if k is not None else "Bars show Pass@1"
    if winner is not None:
        add(f'<circle cx="305" cy="853" r="7" fill="{accent}"/>')
        text(326, 860, "Recommended", 20, accent, weight=600)
    text(532 if winner is not None else 304 if frontier else 72, 860, note, 20, muted)
    text(1528, 860, "rtrvr.ai/habit", 21, muted, right=True)
    add("</svg>")
    return "\n".join(parts)


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<link rel="icon" type="image/svg+xml" href="/favicon.ico">
<title>Habit · Model x Harness Arena</title>
<style>
:root {
  --paper:#f3efe6; --panel:#fffdf8; --ink:#171715; --muted:#68665e;
  --line:1px solid rgba(23,23,21,0.16); --red:#f36b50; --green:#00ad68;
  --blue:#9ddcf6; --amber:#d97706; --ok:#006941; --warn:#8a4500;
  --mono:ui-monospace,"SFMono-Regular",Menlo,Consolas,"Liberation Mono",monospace;
  --pad:clamp(18px,1.9vw,28px);
  font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;
  color:var(--ink); background:var(--paper); font-variant-numeric:tabular-nums;
}
* { box-sizing:border-box }
body,h1,h2,h3,p,figure,blockquote,dl,dd { margin:0 }
[hidden] { display:none!important }
h1,h2,h3,b,strong { font-weight:630 }
h1 { font-size:clamp(34px,3.5vw,54px); letter-spacing:-.052em; line-height:1.08 }
h2 { font-size:22px; letter-spacing:-.035em; line-height:1.25 }
h3 { font-size:16px; letter-spacing:-.015em }
p,small,.hint { color:var(--muted) }
small,.hint { font-size:13px }
p,small,code,dd,li,h2,h3,blockquote,.wrap { overflow-wrap:anywhere }
code,.num,.path,input[type=number],textarea { font:inherit; font-family:var(--mono); font-variant-numeric:tabular-nums }
code,.path,textarea { font-size:13px }
svg { display:block; flex:none }
.icon { width:18px; height:18px; fill:none; stroke:currentColor; stroke-width:1.7;
  stroke-linecap:round; stroke-linejoin:round }
button,input,select,textarea,.button { color:inherit; font:inherit; margin:0; max-width:100%; min-width:0 }
button,.button,select,input[type=checkbox],summary { cursor:pointer }
button,.button {
  display:inline-flex; align-items:center; justify-content:center; gap:9px; text-decoration:none;
  border:var(--line); border-color:#c7c4bb; border-radius:8px; padding:10px 16px;
  background:var(--panel); font-size:14px; font-weight:580; line-height:1.4;
}
button:hover,.button:hover { border-color:var(--ink); background:#f7f4eb }
.primary { background:var(--ink); border-color:var(--ink); color:var(--panel); min-height:46px }
.primary:hover { background:#363732 }
button:disabled { opacity:.54; cursor:default }
button[aria-busy=true] { cursor:progress }
.link { padding:3px 0; background:none; border:none; text-decoration:underline; text-underline-offset:4px }
.icon-button { padding:8px; background:transparent; border-color:transparent }
:focus-visible, input[type=checkbox]:focus-visible+span { outline:3px solid #307391; outline-offset:3px }
input:not([type=checkbox]),select,textarea {
  display:block; width:100%; background:var(--panel); border:1px solid #c8c6bd;
  border-radius:7px; padding:10px 11px; line-height:1.4; font-weight:400;
}
textarea { resize:vertical; font:13px/1.5 var(--mono) }
input[type=checkbox] { accent-color:var(--ink); width:17px; height:17px; flex:none }
label,.label { display:block; font-size:14px; font-weight:550 }
label>:is(input:not([type=checkbox]),textarea,select) { margin-top:6px }
.check { display:flex; align-items:center; gap:10px; cursor:pointer; font-weight:460 }
.shell { max-width:1480px; width:91%; margin:auto }
.row,.spread,.actions,.brand,nav,.tags { display:flex; align-items:center }
.row,.actions,.tags { gap:12px; flex-wrap:wrap }
.spread { gap:16px; justify-content:space-between; flex-wrap:wrap }
.actions { justify-content:flex-end }
.tags { gap:7px }
.stack { display:grid; gap:18px; grid-template-columns:minmax(0,1fr) }
.row>*,.spread>*,.columns>*,.two>*,.toolbar>*,.source>*,.stats>* { min-width:0 }
.brand { gap:11px; letter-spacing:-1.5px; font-weight:720; font-size:31px; line-height:1 }
.brand svg { width:34px; height:34px; margin-right:-5px }
.by { font-size:14px; font-weight:460; letter-spacing:-.2px; color:var(--muted); padding:4px 0 3px 5px }
.mast { min-height:84px }
.mast a.button { padding:7px 13px; font-size:13px }
.mast .icon-button { border:var(--line); border-radius:50%; padding:7px }
.status { display:flex; align-items:center; gap:9px; font-size:13px; font-family:var(--mono) }
.status::before,.dot { content:""; background:var(--amber); width:8px; height:8px; border-radius:50%; display:inline-block }
.online::before,.dot.ok { background:var(--green) }
header { border-bottom:var(--line) }
nav { gap:clamp(22px,3.6vw,60px) }
nav button,nav button:hover {
  border:0; border-radius:0; padding:14px 0 16px; color:var(--muted); background:none;
  font-size:15px; letter-spacing:-.015em; font-weight:540;
}
nav button:hover,nav [aria-selected=true] { color:var(--ink) }
nav [aria-selected=true] { box-shadow:0 2px 0 var(--ink) }
nav [aria-selected=true] svg { stroke-width:2.1 }
main { min-height:68vh }
.intro { margin:clamp(28px,3.5vw,52px) 0 29px; align-items:flex-end }
.intro p { margin-top:11px; font-size:16px }
.intro button { margin-bottom:3px }
.columns { display:grid; grid-template-columns:minmax(0,1fr) clamp(315px,26vw,386px); gap:24px; align-items:start }
.two { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px }
.panel,dialog { background:var(--panel); border:var(--line); border-radius:14px }
.pad { padding:var(--pad) }
.panel-head { padding:20px var(--pad); border-bottom:var(--line) }
.panel-foot { padding:16px var(--pad); border-top:var(--line) }
.source { display:grid; grid-template-columns:minmax(150px,1fr) minmax(160px,1.8fr) 82px 58px;
  gap:16px; align-items:center; padding:17px var(--pad); font-size:14px }
.source+.source,.item+.item { border-top:var(--line) }
.source.labels { color:var(--muted); padding-block:14px; font-size:13px; font-weight:520; border-bottom:var(--line) }
.identity { display:flex; gap:13px; align-items:center; overflow-wrap:anywhere }
.identity strong { display:block; font-size:15px }
.identity small,.matches small { display:block; font-size:12px; margin-top:3px }
.source-icon { display:grid; place-items:center; flex:none; width:38px; height:38px;
  border:var(--line); border-radius:10px; background:#faf8f1 }
.source-icon svg { width:24px; height:24px }
.matches,.end { text-align:right }
.matches strong { font-weight:500 }
.edit-path { position:relative }
.edit-path textarea { margin:0; padding:9px 31px 9px 9px; resize:none; border-color:transparent;
  background:transparent; min-height:39px; color:#42413c; word-break:break-all }
.edit-path textarea:is(:hover,:focus),.edit-path.changed textarea { border:var(--line); background:white }
.edit-path .icon { position:absolute; top:11px; right:8px; pointer-events:none; width:15px; color:var(--muted) }
.edit-path:focus-within .icon { visibility:hidden }
.switch { position:relative; justify-self:end; cursor:pointer; padding-block:7px }
.switch input[type=checkbox],.chip input[type=checkbox] { position:absolute; opacity:0; inset:0; width:100%; height:100%; z-index:1 }
.switch span { display:block; background:#cccac2; width:38px; height:22px; border-radius:20px; padding:3px }
.switch span::before { content:""; display:block; width:16px; height:16px; background:white;
  border-radius:50%; box-shadow:0 1px 2px #17171538 }
.switch input:checked+span { background:var(--green) }
.switch input:checked+span::before { transform:translateX(16px) }
.warn { color:var(--warn) }
.ok-text { color:var(--ok) }
.error { color:#a22c16; overflow-wrap:anywhere }
#connection-error:not(:empty) { margin-top:18px }
.scan { position:sticky; top:20px }
.illustration { border-bottom:var(--line); background:#f9f6ed; border-radius:14px 14px 0 0; overflow:hidden }
.illustration svg { width:100%; height:clamp(130px,11.8vw,178px) }
#scan-stats { padding-bottom:18px; border-bottom:var(--line) }
#scan-stats strong { display:block; font:24px/1.35 var(--mono); letter-spacing:-1px }
.scan .between { display:flex; align-items:center; justify-content:space-between }
.scan .between input { width:90px; margin:0 }
.empty { text-align:center; padding:48px var(--pad); color:var(--muted); font-size:15px }
.empty h3 { color:var(--ink); font-size:19px; margin-bottom:5px }
.empty .button,.empty button { margin-top:18px }
.note:empty { display:none }
.note { font-size:14px; overflow-wrap:anywhere }
.toolbar { display:flex; align-items:flex-end; flex-wrap:wrap; gap:16px; padding:var(--pad) }
.grow { flex:1 1 210px }
.item { padding:20px var(--pad) }
.item .check { align-items:flex-start; font-size:16px; font-weight:600; overflow-wrap:anywhere }
.item .check input { margin-top:4px }
.session-body { margin:13px 0 0 27px; display:grid; gap:10px }
.session-body p,blockquote { white-space:pre-wrap }
blockquote { border-left:3px solid var(--red); padding-left:14px }
.tag,.chip span { display:inline-flex; gap:7px; align-items:center; font-size:13px;
  padding:4px 9px; border-radius:6px; background:#f0eee6; overflow-wrap:anywhere }
.tag.steer { background:#dff2fa }
.tag.caution { background:#fce8d2 }
.tag.failure { background:#fee1da }
.tag.pass { background:#def3e6; color:#005736 }
.chip { cursor:pointer; position:relative; max-width:100% }
.chip span { padding:7px 11px; background:transparent; border:var(--line); font-family:var(--mono); font-weight:400 }
.chip input:checked+span { background:#dff2fa; border-color:#45768b }
.chip input:checked+span::before { content:""; width:7px; height:12px; flex:none;
  border:solid currentColor; border-width:0 1.6px 1.6px 0; transform:rotate(45deg); margin:0 4px 3px 2px }
.list { max-height:320px; overflow:auto }
.list label { padding:12px var(--pad); border-bottom:var(--line); overflow-wrap:anywhere }
.list label:last-child { border-bottom:none }
.list small { display:block; font-weight:400 }
fieldset { border:0; padding:0; margin:0; min-width:0 }
fieldset:disabled { cursor:progress }
.results { margin-top:30px }
.scroll { overflow:auto }
.panel>.scroll { border-radius:0 0 14px 14px }
.toolbar .note { flex-basis:100% }
#rule-results .stack { align-content:start }
table { width:100%; border-collapse:collapse; font-size:14px; text-align:right; white-space:nowrap }
th,td { padding:15px 16px; border-bottom:var(--line) }
th { font-weight:540; color:var(--muted); font-size:13px }
td { font-family:var(--mono); font-size:13px }
td:first-child,th:first-child,.matrix :is(td,th):nth-child(2) { text-align:left }
.matrix :is(td,th) { padding-inline:clamp(8px,1vw,16px) }
.matrix th { white-space:normal; line-height:1.35 }
.matrix td:is(:first-child,:nth-child(2)) { white-space:normal; overflow-wrap:anywhere; min-width:110px }
.matrix td:nth-child(2) { min-width:154px }
.matrix th:nth-child(3) { white-space:nowrap }
tbody tr:last-child td { border:0 }
.frontier { background:#eaf7ee }
meter { width:68px; margin-right:10px; accent-color:var(--green) }
.health { padding:5px 10px; font-family:inherit; font-size:13px }
.chart { display:grid; grid-template-columns:minmax(0,1.65fr) minmax(250px,1fr); gap:24px; align-items:center }
#plot svg { width:100%; max-height:430px }
#plot text { font-family:var(--mono); fill:var(--muted); font-size:13px }
#point-key { display:grid; gap:5px; max-height:350px; overflow:auto }
#point-key button { text-align:left; justify-content:flex-start; background:transparent; border-color:transparent;
  padding:7px; font-weight:450; overflow-wrap:anywhere }
#point-key button:hover { border:var(--line) }
.key { font:13px var(--mono); display:grid; place-items:center; min-width:28px; height:28px;
  border-radius:50%; background:var(--blue) }
.key.best { background:var(--green); color:#101714 }
#scorecard { display:block; width:100%; border-radius:8px; border:var(--line) }
#theme { width:auto }
dl { display:grid; gap:18px }
dl div { display:flex; justify-content:space-between; gap:20px; border-bottom:var(--line); padding-bottom:14px }
dd { text-align:right; font-family:var(--mono) }
ul { margin:0; padding-left:18px }
li+li { margin-top:10px }
dialog { padding:0; width:min(540px,94vw); color:var(--ink); max-height:90dvh }
dialog::backdrop { background:rgba(23,23,21,.34) }
dialog.drawer { margin:0 0 0 auto; width:min(450px,100vw); height:100%; max-height:100dvh; border-radius:0 }
summary { font-weight:560; font-size:14px }
details[open] summary { margin-bottom:10px }
footer { border-top:var(--line); margin-top:45px; padding:20px 0 32px; color:var(--muted); font-size:13px }
@media (max-width:1150px) {
  .shell { width:94% }
  .columns { gap:16px; grid-template-columns:minmax(0,1fr) 295px }
  .source { grid-template-columns:minmax(142px,1fr) minmax(130px,1.35fr) 68px 50px; gap:9px; padding-inline:16px }
  .identity { gap:9px }
  .identity strong { font-size:14px }
  .source-icon { width:32px; height:32px }
  .source-icon svg { width:21px; height:21px }
}
@media (max-width:960px) {
  .columns,.chart { grid-template-columns:minmax(0,1fr) }
  .scan { position:static; display:grid; grid-template-columns:1fr 1.5fr; grid-row:1 }
  .illustration { border-bottom:0; border-right:var(--line); border-radius:14px 0 0 14px; display:grid; align-items:center }
  .illustration svg { height:auto }
  .scan .stack { gap:12px }
  #scan-stats { padding-bottom:10px }
  nav { justify-content:space-between; gap:10px }
  nav button { font-size:14px; gap:6px }
  table,tbody { display:block }
  thead { position:absolute; width:1px; height:1px; overflow:hidden; clip-path:inset(50%) }
  tbody tr { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; padding:var(--pad) }
  tbody tr+tr { border-top:var(--line) }
  tbody tr td,.matrix tr td:nth-child(n) {
    border:0; padding:0; min-width:0; text-align:left; white-space:normal; overflow-wrap:anywhere
  }
  td::before { content:attr(data-label); display:block; margin-bottom:4px; color:var(--muted);
    font:12px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif }
  meter { width:50px }
}
@media (max-width:760px) {
  .shell { width:calc(100% - 32px) }
  .mast { min-height:70px; padding:13px 0 }
  .brand { font-size:27px; gap:7px }
  .by { font-size:12px; padding-left:1px }
  nav { display:grid; grid-template-columns:1fr 1fr; gap:4px 12px; padding-bottom:10px }
  nav button,nav button:hover { justify-content:flex-start; text-align:left; padding:9px 0; font-size:13px }
  nav .icon { width:16px }
  .intro { align-items:flex-start; margin:26px 0 20px }
  .intro p { font-size:15px }
  .two { grid-template-columns:minmax(0,1fr) }
  .toolbar { flex-direction:column; align-items:stretch }
  .toolbar .grow { flex:auto }
  .actions { justify-content:flex-start }
  .session-body { margin-left:0 }
  .chart { gap:14px }
  .source { grid-template-columns:minmax(0,1fr) 74px 48px; gap:9px 13px; padding:15px }
  .source.labels { display:none }
  .source .edit-path { grid-area:2 / 1 / 3 / -1 }
  .source .edit-path textarea { border:var(--line) }
  .source .matches strong::after { content:" files"; font:12px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif }
  .matches small { margin-top:0 }
  .source .identity small { overflow-wrap:normal }
}
@media (max-width:560px) {
  .scan { display:block }
  .illustration { display:none }
  .scan .stack { gap:15px }
  .scan .between input { width:78px }
  #scan-stats { display:flex; gap:20px }
  #scan-stats strong { font-size:20px }
  .status { font-size:12px }
  .row { gap:9px }
  .identity { gap:7px }
  .source-icon { width:27px; height:27px; border-radius:7px }
  .source-icon svg { width:18px; height:18px }
  .source { gap:9px; grid-template-columns:minmax(0,1fr) 66px 40px }
  .source .matches { font-size:13px }
  .source .identity small { font-size:11px }
  .intro .button,.intro button,.primary { width:100% }
  nav button,nav button:hover { padding:8px 0; font-size:12.5px }
  .panel-head { gap:11px }
  .stack { gap:14px }
  #point-key { max-height:none }
  .chart { padding-inline:11px }
  tbody tr { grid-template-columns:repeat(2,minmax(0,1fr)) }
  .matrix tr td:nth-child(2) { grid-column:1/-1; grid-row:1 }
  .matrix tr td:nth-child(2),#rule-results td:first-child { font-weight:650 }
  footer { margin-top:26px }
}
@media (max-width:620px) {
  .mast .brand { display:grid; grid-template-columns:auto 1fr; gap:1px 7px; font-size:23px }
  .mast .brand svg { grid-row:1/3 }
  .mast .by { grid-column:2; padding:0; font-size:11px }
}
@media (max-width:495px) {
  .mast { gap:8px }
  .mast .row { gap:7px }
  .mast .status.online { font-size:0; gap:0 }
  .mast a.button { padding-inline:7px }
}
@media (max-width:410px) {
  nav .icon { display:none }
  .source .identity small { overflow-wrap:anywhere }
}
</style>
</head>
<body>
<svg width="0" height="0" aria-hidden="true" style="position:absolute">
  <defs>
    <symbol id="folder" viewBox="0 0 24 24"><path d="M3 6a2 2 0 0 1 2-2h5l2.5 3H19a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2ZM3 10h18"/></symbol>
    <symbol id="pulse" viewBox="0 0 24 24"><path d="M2 12h5l3-9 4 18 3-9h5"/></symbol>
    <symbol id="grid" viewBox="0 0 24 24"><path d="M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"/></symbol>
    <symbol id="rules-icon" viewBox="0 0 24 24"><path d="M4 3h6v18H4zM4 8h3M4 12h4M4 16h3M15 5h6M15 11h6M15 17h6"/></symbol>
    <symbol id="plus" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></symbol>
    <symbol id="edit" viewBox="0 0 24 24"><path d="m15 6 3 3M4 20l4-1L21 6l-3-3L5 16z"/></symbol>
    <symbol id="scan-icon" viewBox="0 0 24 24"><path d="M3 9V4h5M16 4h5v5M3 15v5h5M16 20h5v-5M2 12h20"/></symbol>
    <symbol id="refresh-icon" viewBox="0 0 24 24"><path d="M20 5v6h-6M20 11a8 8 0 1 0-2 6"/></symbol>
    <symbol id="close" viewBox="0 0 24 24"><path d="M5 5l14 14M5 19 19 5"/></symbol>
  </defs>
</svg>
<header>
  <div class="shell">
    <div class="mast spread">
      <div class="brand">""" + RTRVR_MARK + r"""Habit<span class="by">by rtrvr.ai</span></div>
      <div class="row"><a class="button" href="/spatial">Habit Spatial &rarr;</a><span class="status" id="connection" role="status">Connecting</span>
        <button id="refresh" class="icon-button" aria-label="Refresh workspace" title="Refresh workspace"><svg class="icon"><use href="#refresh-icon"/></svg></button>
      </div>
    </div>
    <nav role="tablist" aria-label="Habit workspace">
      <button role="tab" aria-selected="true" aria-controls="sources" id="sources-tab"><svg class="icon"><use href="#folder"/></svg>Sources &amp; Paths</button>
      <button role="tab" aria-selected="false" aria-controls="inbox" id="inbox-tab"><svg class="icon"><use href="#pulse"/></svg>Steering &amp; Failures</button>
      <button role="tab" aria-selected="false" aria-controls="arena" id="arena-tab"><svg class="icon"><use href="#grid"/></svg>Model x Harness Arena</button>
      <button role="tab" aria-selected="false" aria-controls="rules" id="rules-tab"><svg class="icon"><use href="#rules-icon"/></svg>Context Rules A/B</button>
    </nav>
  </div>
</header>
<main class="shell">
  <p id="connection-error" class="error" role="alert"></p>
  <section role="tabpanel" id="sources" aria-labelledby="sources-tab">
    <div class="intro spread">
      <div><h1>Session sources</h1><p>Choose which local logs to scan for failed runs and human steering.</p></div>
      <button data-open="custom-source"><svg class="icon"><use href="#plus"/></svg>Add Custom CLI / Path</button>
    </div>
    <div class="columns">
      <div class="panel">
        <div class="source labels"><span>Source</span><span>Session paths</span><span class="end">Files</span><span class="end">Scan</span></div>
        <fieldset id="source-list" aria-label="Session sources"><div class="empty">Loading sources…</div></fieldset>
        <div class="panel-foot spread" id="pending" hidden>
          <small>Scan saves your changes first.</small>
          <button id="save-sources">Save changes</button>
        </div>
      </div>
      <aside class="panel scan">
        <figure class="illustration" aria-hidden="true">
          <svg viewBox="0 0 352 166" fill="none">
            <defs><pattern id="dots" width="12" height="12" patternUnits="userSpaceOnUse"><circle cx="6" cy="6" r=".9" fill="#171715" opacity=".18"/></pattern></defs>
            <path fill="url(#dots)" d="M-60 0h472v166H-60z"/>
            <g stroke="#171715" stroke-linejoin="round">
              <path d="M52 32h10m-5-5v10m226-5h10m-5-5v10M52 133h10m-5-5v10m226-5h10m-5-5v10" opacity=".5"/>
              <g stroke-width="1.6">
                <path fill="#171715" d="m92 107 106-36 64 31-100 46z"/>
                <path fill="#9ddcf6" d="m91 100 102-41 70 35v5l-102 44-70-38z"/>
                <path d="m91 100 70 38 102-44m-102 44v5"/>
                <path fill="#f36b50" d="m91 82 102-41 70 35v5l-102 44-70-38z"/>
                <path d="m91 82 70 38 102-44m-102 44v5"/>
                <path fill="#fffdf8" d="m91 62 102-41 70 35v5l-102 44-70-38z"/>
                <path d="m91 62 70 38 102-44m-102 44v5"/>
                <path d="m134 55 50-20m-41 25 26-11m-17 16 43-18m-34 23 36-15m-26 20 19-8" stroke-width="2.5"/>
                <path d="M78 59 273 91" stroke="#00794a" stroke-dasharray="4 4"/>
                <path d="m239 81 21 21a5 5 0 0 1-7 7l-21-21z" fill="#171715"/>
                <circle cx="215" cy="64" r="31" fill="#fffdf8"/>
                <circle cx="215" cy="64" r="25" fill="#00ad68"/>
                <path d="m203 64 8 8 16-17" stroke-width="4"/>
              </g>
            </g>
          </svg>
        </figure>
        <form class="pad stack" id="scan">
          <h2>Scan settings</h2>
          <div class="two" id="scan-stats">
            <div><strong id="enabled-count">0</strong><small>Sources enabled</small></div>
            <div><strong id="file-count">0</strong><small>Matched files</small></div>
          </div>
          <label class="between">Session limit<input id="limit" type="number" min="1" value="100" required></label>
          <label class="check"><input id="flagged" type="checkbox" checked>Only flagged sessions</label>
          <button class="primary" id="scan-button"><svg class="icon"><use href="#scan-icon"/></svg>Scan Selected Paths</button>
          <p id="scan-note" class="note" role="status"></p>
        </form>
      </aside>
    </div>
  </section>
  <section role="tabpanel" id="inbox" aria-labelledby="inbox-tab" hidden>
    <div class="intro"><h1>Steering &amp; failures</h1><p>Review the original prompt, the failure and the human feedback before compiling a sealed verifier.</p></div>
    <form class="panel toolbar" id="compile">
      <label class="grow">Task output directory<input class="path" id="out-dir" required value=".habit/tasks"></label>
      <button class="primary" id="compile-button">Compile Selected to Sealed Tasks</button>
      <p class="note" id="compile-note" role="status"></p>
    </form>
    <div class="panel results" id="checks" hidden></div>
    <div class="panel results">
      <div class="panel-head spread">
        <h2 id="session-count">Sessions</h2>
        <label class="check"><input id="all-sessions" type="checkbox">Select all</label>
      </div>
      <div id="sessions"></div>
    </div>
  </section>
  <section role="tabpanel" id="arena" aria-labelledby="arena-tab" hidden>
    <div class="intro"><h1>Model x Harness Arena</h1><p>Compare verified pass rate, cost and wrapper overhead on the same tasks.</p></div>
    <form id="run" class="stack">
      <div class="two">
        <div class="panel">
          <div class="panel-head spread"><h2>Compiled tasks</h2><label class="check"><input id="all-tasks" type="checkbox">Select all</label></div>
          <div id="tasks" class="list"></div>
        </div>
        <div class="panel">
          <div class="panel-head spread"><h2>Harnesses</h2><button type="button" data-open="custom-harness" class="link">Add Custom Harness</button></div>
          <div id="harnesses" class="list"></div>
        </div>
      </div>
      <div class="panel pad stack">
        <h2>Models</h2>
        <div class="tags" id="models"></div>
        <label>Additional model IDs <small>Separate with commas</small>
          <input class="path" id="extra" placeholder="ollama/my-model, vllm/custom" autocomplete="off" list="model-options">
        </label>
        <datalist id="model-options"></datalist>
      </div>
      <div class="panel">
        <div class="toolbar">
          <label class="grow">Trials per task (k)<input type="number" min="1" id="trials" value="3" required></label>
          <label class="grow">Spend limit per trial ($)<input type="number" min="0.000001" step="any" id="spend" value="1.00" required></label>
          <button class="primary" id="run-button">Run Arena Matrix</button>
        </div>
        <div class="panel-foot spread"><span class="hint" id="run-summary"></span><p id="run-note" class="note" role="status"></p></div>
      </div>
    </form>
    <div class="stack results" id="results" hidden>
      <div class="panel">
        <div class="panel-head spread"><h2 id="report-name">Comparison matrix</h2><span class="hint" id="report-info"></span></div>
        <div class="scroll" id="matrix" tabindex="0" role="region" aria-label="Comparison matrix"></div>
      </div>
      <div class="panel pad stack">
        <h2>Pareto frontier</h2>
        <p class="hint">Higher Pass@1 and lower cost put a run closer to the upper left. Green marks Pareto optimal results.</p>
        <div class="chart"><div id="plot"></div><div id="point-key"></div></div>
      </div>
    </div>
    <div class="panel pad stack results">
      <div class="spread"><h2>Release-day scorecard</h2>
        <div class="actions">
          <select id="theme" aria-label="Scorecard theme"><option value="obsidian">Obsidian</option><option value="paper">Paper</option></select>
          <a class="button" id="download" href="/api/scorecard.svg?theme=obsidian" download="habit-scorecard.svg">Download X/LinkedIn Scorecard (SVG)</a>
        </div>
      </div>
      <p id="preview-note">Run the matrix to preview the latest scorecard.</p>
      <img id="scorecard" hidden alt="Release-day scorecard with verified pass rates and cost by model and harness">
    </div>
  </section>
  <section role="tabpanel" id="rules" aria-labelledby="rules-tab" hidden>
    <div class="intro"><h1>Context rules A/B</h1><p>Measure how CLAUDE.md or AGENTS.md changes verified pass rate and token use.</p></div>
    <form class="panel toolbar" id="optimize">
      <label class="grow">Rules path<input class="path" required id="rules-path" value="AGENTS.md" placeholder="path/to/CLAUDE.md"></label>
      <label class="grow">Harness<select id="rule-harness" required></select></label>
      <label class="grow">Model<input class="path" list="model-options" required id="rule-model" placeholder="Model ID"></label>
      <button class="primary">Run Empirical A/B Test</button>
      <p class="note" id="rules-note" role="status"></p>
    </form>
    <div id="rule-results" class="stack results" hidden></div>
  </section>
  <footer class="spread"><span>Habit v0.4 · Retriever AI</span><span class="num">rtrvr.ai/habit</span></footer>
</main>
<dialog id="custom-source" aria-labelledby="source-title">
  <div class="panel-head spread"><h2 id="source-title">Add Custom CLI / Path</h2><button class="icon-button" data-close aria-label="Close"><svg class="icon"><use href="#close"/></svg></button></div>
  <form class="pad stack" id="add-source">
    <div class="two">
      <label>Source ID<input name="source_id" placeholder="my-cli" required></label>
      <label>Display name<input name="display_name" placeholder="My CLI" required></label>
    </div>
    <label>Paths <small>Separate with commas or new lines</small>
      <textarea rows="3" name="paths" required placeholder="~/.my-cli/sessions/*.jsonl"></textarea>
    </label>
    <label>Format<select name="format">
      <option>auto</option><option>jsonl</option><option>json</option><option>sqlite</option>
      <option>markdown</option><option>atif</option><option>otlp</option>
    </select></label>
    <label>Field map <small>Optional JSON object</small>
      <textarea rows="3" name="field_map" spellcheck="false" placeholder='{"role_field":"role","content_field":"text","cwd_field":"cwd"}'></textarea>
      <small>For SQLite, include sqlite_query in the field map.</small>
    </label>
    <p class="note" role="alert"></p><button class="primary">Save source</button>
  </form>
</dialog>
<dialog id="custom-harness" aria-labelledby="harness-title">
  <div class="panel-head spread"><h2 id="harness-title">Add Custom Harness</h2><button class="icon-button" data-close aria-label="Close"><svg class="icon"><use href="#close"/></svg></button></div>
  <form class="pad stack" id="add-harness">
    <div class="two">
      <label>Harness ID<input name="harness_id" required placeholder="my-cli"></label>
      <label>Display name<input name="display_name" required placeholder="My CLI"></label>
    </div>
    <label>Command template<textarea name="command_template" rows="3" required spellcheck="false" placeholder="my-cli run --model {model} --prompt {prompt}"></textarea></label>
    <label>Protocol<select name="protocol"><option>auto</option><option>openai</option><option>anthropic</option></select></label>
    <p class="note" role="alert"></p><button class="primary">Save harness</button>
  </form>
</dialog>
<dialog class="drawer" id="health" aria-labelledby="health-title">
  <div class="panel-head spread"><h2 id="health-title">OSS Tool Health</h2><button class="icon-button" data-close aria-label="Close"><svg class="icon"><use href="#close"/></svg></button></div>
  <div id="details" class="pad stack"></div>
</dialog>
<script type="application/json" id="bootstrap">__BOOTSTRAP_JSON__</script>
<script>
"use strict";
window.__HABIT_BOOTSTRAP__ = JSON.parse(document.getElementById("bootstrap").textContent);
(() => {
  const $ = id => document.getElementById(id);
  const all = selector => [...document.querySelectorAll(selector)];
  const boot = window.__HABIT_BOOTSTRAP__ || {};
  const state = {sources:[], sessions:[], tasks:[], harnesses:[], cells:[]};
  const presets = [
    "claude-sonnet-4-6", "gpt-5.4", "gemini-2.5-pro", "ollama/qwen4:35b", "ollama/qwen3.5:9b",
    "openrouter/deepseek/deepseek-v4", "openrouter/moonshotai/kimi-k3.1", "openrouter/z-ai/glm-5.3", "vllm/custom"
  ];
  const builtins = ["habit-mcp", "claude-code", "codex", "opencode", "gemini-cli", "goose"];
  const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({
    "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"
  })[c]);
  const array = value => Array.isArray(value) ? value : value == null ? [] : [value];
  const list = (obj, key) => Array.isArray(obj) ? obj : Array.isArray(obj?.[key]) ? obj[key] : null;
  const split = value => value.split(/[,\n]/).map(v => v.trim()).filter(Boolean);
  const num = v => v == null || v === "" || !Number.isFinite(Number(v)) ? null : Number(v);
  const integer = v => num(v)?.toLocaleString("en-US") ?? "n/a";
  const pct = v => num(v) == null ? "n/a" : (100 * v).toFixed(1) + "%";
  const points = v => num(v) == null ? "n/a" : Number(v).toFixed(1) + "%";
  const usd = v => num(v) == null || v < 0 ? "n/a" : v > 0 && v < .0001 ? "<$0.0001" :
    "$" + Number(v).toLocaleString("en-US", {minimumFractionDigits:2, maximumFractionDigits:4});
  const bytes = n => n >= 1048576 ? (n / 1048576).toFixed(1) + " MB" :
    n >= 1024 ? (n / 1024).toFixed(1) + " KB" : integer(n) + " B";
  const selected = id => all(`#${id} input:checked`).map(el => el.value);
  const nameOf = item => typeof item === "string" ? item : item.display_name || item.title || item.name;
  const idOf = item => typeof item === "string" ? item : item.task_id ?? item.harness_id ?? item.id;
  const empty = (title, body, go, action) => `<div class="empty"><h3>${title}</h3><p>${body}</p>
    ${go ? `<button type="button" data-go="${go}">${action}</button>` : ""}</div>`;
  function note(el, message = "", error = false) {
    el.classList.toggle("error", error);
    el.textContent = message;
  }
  function labelCells(container) {
    const headers = [...container.querySelectorAll("th")].map(th => th.textContent);
    for (const cell of container.querySelectorAll("td")) cell.dataset.label = headers[cell.cellIndex];
  }
  async function api(path, body) {
    const res = await fetch(path, body === undefined ? {cache:"no-store"} : {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)
    });
    const raw = await res.text();
    let data;
    try { data = raw ? JSON.parse(raw) : {}; }
    catch { throw new Error(`${path} returned HTTP ${res.status} without valid JSON.`); }
    if (!res.ok || data?.error || data?.ok === false) {
      const error = data?.error ?? data?.detail ?? data?.message;
      throw new Error(error?.message || (typeof error === "string" && error) || `${path} failed (HTTP ${res.status}).`);
    }
    return data ?? {};
  }

  // Keep work in each tab intact when switching between stages.
  const tabs = all('[role="tab"]');
  function show(id, focus = true) {
    tabs.forEach(tab => {
      const panel = $(tab.getAttribute("aria-controls"));
      const active = panel.id === id;
      panel.hidden = !active;
      tab.tabIndex = active ? 0 : -1;
      tab.setAttribute("aria-selected", String(active));
      if (active && focus) tab.focus({preventScroll:true});
    });
    if (focus) window.scrollTo(0, 0);
    if (id === "arena" && !$("scorecard").hasAttribute("src")) updateScorecard();
  }
  tabs.forEach((tab, i) => {
    tab.onclick = () => show(tab.getAttribute("aria-controls"));
    tab.onkeydown = e => {
      const next = {ArrowLeft:i-1, ArrowRight:i+1, Home:0, End:tabs.length-1}[e.key];
      if (next == null) return;
      e.preventDefault();
      tabs[(next + tabs.length) % tabs.length].click();
    };
  });
  document.addEventListener("click", event => {
    const btn = event.target.closest("button");
    if (!btn) return;
    if (btn.dataset.go) show(btn.dataset.go);
    if (btn.dataset.open) $(btn.dataset.open).showModal();
    if (btn.hasAttribute("data-close")) btn.closest("dialog").close();
    if (btn.dataset.cell != null) healthDetails(state.cells[Number(btn.dataset.cell)]);
  });

  // Source paths are editable in place. Save a complete config before scanning.
  let dirty = false, syncing = false, sourceBusy = false;
  function sourceIcon(id) {
    const shapes = {
      "claude-code":`<g stroke="#cb5638" stroke-width="2.6">${Array.from({length:6}, (_,i) =>
        `<path d="M12 1v22" transform="rotate(${30*i} 12 12)"/>`).join("")}</g>`,
      codex:'<path d="m8 5-6 7 6 7M16 5l6 7-6 7M14 3l-4 18" fill="none" stroke="#1c6961" stroke-width="2.4"/>',
      antigravity:'<path d="M2 20C7 18 8 4 12 4s5 14 10 16" fill="none" stroke="#3c6ec3" stroke-width="3.5"/>',
      cursor:'<path d="m3 2 18 10-8 2-4 8z"/><path d="m3 2 10 12" stroke="white"/>',
      "gemini-cli":'<path d="M12 0Q13 11 24 12Q13 13 12 24Q11 13 0 12Q11 11 12 0" fill="#4376ce"/>',
      goose:'<path d="M3 7h6a4 4 0 1 1 6 4v4h6q-1 7-11 6V10H3z"/><circle cx="13" cy="6.5" r="1" fill="white"/>',
      opencode:'<path fill-rule="evenodd" d="M3 2h18v20H3zM8 7v10h8V7z"/><path fill="#adada9" d="M8 12h8v5H8z"/>'
    };
    const shape = Object.hasOwn(shapes,id) ? shapes[id] :
      '<path d="m4 6 6 6-6 6m9 0h7" stroke="currentColor" fill="none" stroke-width="2"/>';
    return `<span class="source-icon"><svg viewBox="0 0 24 24" aria-hidden="true">${shape}</svg></span>`;
  }
  function sourceStats() {
    const enabled = state.sources.filter(s => s.enabled !== false);
    $("enabled-count").textContent = enabled.length + " / " + state.sources.length;
    $("file-count").textContent = integer(enabled.reduce((n,s) => n + (num(s.matched_files) ?? 0), 0));
    $("pending").hidden = !dirty;
    $("scan-button").disabled = sourceBusy || !enabled.length;
    $("source-list").disabled = sourceBusy;
    $("save-sources").disabled = sourceBusy;
    document.querySelector('[data-open="custom-source"]').disabled = sourceBusy;
    $("refresh").disabled = sourceBusy || syncing;
  }
  function fitPath(el) {
    if (!el.clientWidth) return;
    el.style.height = "auto";
    el.style.height = Math.min(160, el.scrollHeight + 2) + "px";
  }
  function renderSources(sources) {
    state.sources = sources;
    $("source-list").innerHTML = sources.map((s,i) => {
      const name = esc(s.display_name || s.source_id);
      const meta = [s.format, String(s.confidence ?? "").replaceAll("_"," ")].filter(Boolean).join(" · ");
      return `<div class="source" data-index="${i}">
        <div class="identity">${sourceIcon(s.source_id)}<div><strong>${name}</strong><small>${esc(meta)}</small></div></div>
        <div class="edit-path">
          <textarea rows="1" spellcheck="false" aria-label="Paths for ${name}" placeholder="Add a path">${esc(array(s.paths).join("\n"))}</textarea>
          <svg class="icon"><use href="#edit"/></svg>
          ${s.expiry_warning ? `<small class="warn">${esc(s.expiry_warning)}</small>` : ""}
          ${Object.keys(s.field_map || {}).length ? `<details><summary>Field map</summary><code>${esc(JSON.stringify(s.field_map))}</code></details>` : ""}
        </div>
        <div class="matches num"><strong>${integer(s.matched_files)}</strong><small>${bytes(s.total_bytes)}</small></div>
        <label class="switch"><input aria-label="Enable ${name}" type="checkbox" ${s.enabled !== false ? "checked" : ""}><span></span></label>
      </div>`;
    }).join("") || empty("No sources configured", "Add a CLI or a path to your session logs.");
    all(".edit-path textarea").forEach(fitPath);
    sourceStats();
  }
  new ResizeObserver(() => all(".edit-path textarea").forEach(fitPath)).observe($("source-list"));
  $("source-list").oninput = e => {
    const el = e.target, s = state.sources[el.closest(".source").dataset.index];
    if (el.type === "checkbox") s.enabled = el.checked;
    else {
      s.paths = split(el.value);
      el.parentElement.classList.add("changed");
      fitPath(el);
    }
    dirty = true;
    note($("scan-note"));
    sourceStats();
  };
  async function persistSources() {
    if (!dirty) return;
    const sources = state.sources.map(({source_id,display_name,paths,format,enabled,confidence,field_map}) =>
      ({source_id,display_name,paths,format,enabled,confidence,field_map}));
    const saved = await api("/api/sources", {sources});
    dirty = false;
    renderSources(list(saved,"sources") || state.sources);
  }
  async function sourceAction(action, status = $("scan-note")) {
    if (sourceBusy) return;
    sourceBusy = true;
    sourceStats();
    try {
      note(status, dirty ? "Saving source changes…" : "");
      await persistSources();
      await action();
    } catch (e) { note(status,e.message,true); }
    finally { sourceBusy = false; sourceStats(); }
  }
  $("save-sources").onclick = () => sourceAction(async () => {
    note($("scan-note"),"Source changes saved.");
    renderSources(list(await api("/api/sources"),"sources") || state.sources);
  });
  $("scan").onsubmit = event => {
    event.preventDefault();
    const limit = $("limit").valueAsNumber, only_flagged = $("flagged").checked;
    sourceAction(async () => {
      note($("scan-note"), "Scanning selected paths…");
      const data = await api("/api/discover", {limit, only_flagged});
      const sessions = list(data,"sessions") || data.discovered_sessions || [];
      if (Array.isArray(data.sources)) renderSources(data.sources);
      renderSessions(sessions);
      $("checks").hidden = true;
      note($("compile-note"));
      note($("scan-note"), `Found ${sessions.length} session${sessions.length === 1 ? "" : "s"}.`);
      if (!$("sources").hidden) show("inbox");
    });
  };
  function fields(form) {
    const values = Object.fromEntries(new FormData(form));
    for (const key of Object.keys(values)) values[key] = values[key].trim();
    return values;
  }
  function finishDialog(form) {
    form.closest("dialog").close();
    form.reset();
    note(form.querySelector(".note"));
  }
  $("add-source").onsubmit = async event => {
    event.preventDefault();
    const form = event.target, status = form.querySelector(".note");
    const upsert = fields(form);
    upsert.paths = split(upsert.paths);
    if (!upsert.paths.length || !upsert.source_id || !upsert.display_name)
      return note(status,"Enter a source ID, display name and path.",true);
    try {
      const map = JSON.parse(upsert.field_map || "{}");
      if (!map || Array.isArray(map) || typeof map !== "object") throw Error();
      // The importer looks up role, content and cwd by their canonical field names.
      for (const name of ["role","content","cwd"]) {
        const hint = name + "_field";
        if (Object.hasOwn(map,hint)) map[name] ??= map[hint];
      }
      upsert.field_map = map;
    } catch { return note(status,"Enter a JSON object for the field map.",true); }
    upsert.enabled = true;
    upsert.confidence = "user_configured";
    await sourceAction(async () => {
      note(status,"Saving source…");
      const result = await api("/api/sources", {upsert});
      const sources = list(result,"sources") || list(await api("/api/sources"),"sources");
      if (sources) renderSources(sources);
      finishDialog(form);
      note($("scan-note"),"Saved " + upsert.display_name + ".");
    },status);
  };

  // Inbox and bidirectional checks.
  const signals = {
    human_steering:"steer", turn_aborted:"failure", tool_error_cascade:"failure",
    unverified_success_claim:"caution", abandoned_high_burn:"caution", git_human_fix_correlated:"steer"
  };
  function syncSelection(id) {
    const inputs = all(`#${id} input[type=checkbox]`);
    const n = inputs.filter(el => el.checked).length;
    const toggle = $("all-" + id);
    toggle.disabled = !inputs.length;
    toggle.checked = !!n && n === inputs.length;
    toggle.indeterminate = n > 0 && !toggle.checked;
    if (id === "sessions") {
      $("session-count").textContent = `Sessions · ${n} of ${inputs.length} selected`;
      $("compile-button").disabled = n === 0 || $("compile").hasAttribute("aria-busy");
    }
  }
  for (const id of ["sessions","tasks"]) {
    $("all-" + id).onchange = e => {
      all(`#${id} input[type=checkbox]`).forEach(el => el.checked = e.target.checked);
      syncSelection(id);
      if (id === "tasks") runSummary();
    };
    $(id).onchange = () => syncSelection(id);
  }
  function renderSessions(sessions, keep = []) {
    state.sessions = sessions;
    $("sessions").innerHTML = sessions.map(s => {
      const source = state.sources.find(row => row.source_id === s.source_id);
      const prompt = s.instruction || s.original_prompt || s.prompt_preview || s.prompt || s.title || s.session_id;
      const feedback = array(s.human_feedback ?? s.human_feedback_quote).filter(Boolean);
      const tokens = s.tokens ?? s.total_tokens ?? (s.input_tokens == null && s.output_tokens == null ?
        null : (num(s.input_tokens) ?? 0) + (num(s.output_tokens) ?? 0));
      return `<article class="item">
        <div class="spread">
          <label class="check"><input type="checkbox" value="${esc(s.session_id)}" ${keep.includes(s.session_id) ? "checked" : ""}>
            ${esc(source?.display_name || s.source_cli || s.source_id)}<code>${esc(s.cwd)}</code>
          </label>
          <code>${esc(usd(s.cost_usd))} · ${integer(tokens)} tokens</code>
        </div>
        <div class="session-body">
          <div class="tags">${array(s.signals).map(signal =>
            `<span class="tag ${Object.hasOwn(signals,signal) ? signals[signal] : ""}" title="${esc(signal)}">${esc(String(signal).replaceAll("_"," "))}</span>`).join("")}</div>
          <h3>${esc(prompt)}</h3>
          <p>${esc(s.failure_summary || s.agent_failure_summary || "No failure summary recorded.")}</p>
          ${feedback.map(q => `<blockquote>${esc(q)}</blockquote>`).join("")}
        </div>
      </article>`;
    }).join("") || empty("No sessions to review", "Scan another path or include sessions without flags.", "sources", "Review sources");
    syncSelection("sessions");
  }
  function renderChecks(data, tasks) {
    const rows = data.v4v_checks ?? data.results ?? data.compiled ?? data.v4v ?? tasks;
    const results = array(rows).map(item => {
      const v = item.v4v ?? item.verification ?? item;
      const failed = num(v.failed_run_score ?? v.failed_run ?? v.failed_score);
      const fixed = num(v.human_fix_score ?? v.human_fix ?? v.fixed_score);
      const passed = item.v4v_passed ?? item.v4v_calibrated ?? item.v4v_ok ?? v.passed ?? v.ok ?? (typeof v === "boolean" ? v : null);
      const mismatch = (failed != null && failed !== 0) || (fixed != null && fixed !== 1);
      const status = mismatch || passed === false ? "Review" :
        passed === true || (failed === 0 && fixed === 1) ? "Passed" : "Unreported";
      return `<div class="item spread"><div><strong class="wrap">${esc(item.title || item.task_id || item.session_id || "V4V")}</strong>
        ${item.detail ? `<p class="hint">${esc(item.detail)}</p>` : ""}</div>
        <div class="tags"><code>Failed Run = ${failed?.toFixed(1) ?? "n/a"}</code>
          <code>Human Fix = ${fixed?.toFixed(1) ?? "n/a"}</code>
          <span class="tag ${status === "Passed" ? "pass" : "caution"}">${status}</span></div></div>`;
    });
    $("checks").innerHTML = `<div class="panel-head spread">
      <div><h2>V4V bidirectional checks</h2><small>Expected scores · Failed Run = 0.0, Human Fix = 1.0</small></div>
      <button data-go="arena">Open arena</button></div>${results.join("") || '<p class="item">No check results returned.</p>'}`;
    $("checks").hidden = false;
  }
  // Prevent repeated submissions while discovery, compilation or trials are in flight.
  function submit(id, pending, action) {
    const form = $(id), button = form.querySelector(".primary");
    const status = form.querySelector(".note");
    form.onsubmit = async event => {
      event.preventDefault();
      if (form.hasAttribute("aria-busy")) return;
      form.setAttribute("aria-busy","true");
      button.disabled = true;
      note(status,pending);
      try { await action(status,form); }
      catch (e) { note(status,e.message,true); }
      finally {
        form.removeAttribute("aria-busy");
        button.disabled = false;
        syncSelection("sessions");
        runSummary();
      }
    };
  }
  submit("compile","Checking the failed run and the human fix…", async status => {
    const session_ids = selected("sessions"), out_dir = $("out-dir").value.trim();
    if (!session_ids.length || !out_dir) throw Error("Select sessions and enter an output directory.");
    $("checks").hidden = true;
    const data = await api("/api/compile", {session_ids,out_dir});
    const tasks = list(data,"tasks") || data.compiled_tasks || [];
    renderChecks(data,tasks);
    const ids = tasks.map(idOf).filter(Boolean);
    if (ids.length) renderTasks(tasks,ids);
    const refreshed = list(await api("/api/tasks"),"tasks");
    if (refreshed) renderTasks(refreshed,ids);
    note(status,"Compilation complete.");
  });

  function renderTasks(tasks, chosen = selected("tasks")) {
    state.tasks = tasks;
    $("tasks").innerHTML = tasks.map(task => {
      const id = idOf(task);
      const meta = [nameOf(task) !== id && id, task.v4v_calibrated === true && "V4V sealed",
        task.v4v_calibrated === false && "V4V uncalibrated"].filter(Boolean).join(" · ");
      return `<label class="check"><input type="checkbox" value="${esc(id)}" ${chosen.includes(id) ? "checked" : ""}>
        <span>${esc(nameOf(task) || task.instruction || id)}<small>${esc(meta)}</small></span></label>`;
    }).join("") || empty("No compiled tasks","Compile sessions to run trials.","inbox","Review sessions");
    syncSelection("tasks");
    runSummary();
  }
  function renderHarnesses(harnesses, chosen = selected("harnesses")) {
    const previous = $("rule-harness").value;
    state.harnesses = harnesses;
    $("harnesses").innerHTML = harnesses.map(h => {
      const id = idOf(h);
      const meta = [nameOf(h) !== id && id, h.protocol, h.installed === false && "CLI not found"].filter(Boolean).join(" · ");
      return `<label class="check"><input type="checkbox" value="${esc(id)}" ${chosen.includes(id) ? "checked" : ""}>
        <span>${esc(nameOf(h) || id)}<small>${esc(meta)}</small></span></label>`;
    }).join("") || empty("No harnesses","Add a custom harness to run trials.");
    $("rule-harness").innerHTML = harnesses.map(h =>
      `<option value="${esc(idOf(h))}" ${previous === idOf(h) ? "selected" : ""}>${esc(nameOf(h) || idOf(h))}</option>`).join("");
    runSummary();
  }
  submit("add-harness","Saving harness…",async (status,form) => {
    const harness = fields(form);
    if (Object.values(harness).some(v => !v)) throw Error("Complete each harness field.");
    const data = await api("/api/harnesses",harness);
    const harnesses = list(data,"harnesses") || list(await api("/api/harnesses"),"harnesses");
    if (harnesses) renderHarnesses(harnesses,[...selected("harnesses"),harness.harness_id]);
    finishDialog(form);
  });
  function renderModels(models) {
    const ids = [...new Set([...presets,...array(models).filter(v => typeof v === "string")])];
    const chosen = selected("models");
    $("models").innerHTML = ids.map(id => `<label class="chip">
      <input type="checkbox" value="${esc(id)}" ${chosen.includes(id) ? "checked" : ""}><span>${esc(id)}</span></label>`).join("");
    $("model-options").innerHTML = ids.map(id => `<option value="${esc(id)}"></option>`).join("");
    runSummary();
  }
  function matrixInput() {
    return {
      task_ids:selected("tasks"), harnesses:selected("harnesses"),
      models:[...new Set([...selected("models"), ...split($("extra").value)])],
      trials_k:$("trials").valueAsNumber, max_trial_spend_usd:$("spend").valueAsNumber
    };
  }
  function runSummary() {
    const p = matrixInput();
    const trials = p.task_ids.length * p.harnesses.length * p.models.length * p.trials_k;
    $("run-summary").textContent = trials > 0 ?
      `${integer(trials)} trials · ${usd(trials * p.max_trial_spend_usd)} total spend limit` :
      "Select at least one task, harness and model.";
    $("run-button").disabled = !(trials > 0) || $("run").hasAttribute("aria-busy");
  }
  $("run").oninput = runSummary;
  submit("run","Running trials…",async status => {
    const result = await api("/api/arena/run",matrixInput());
    const report = result.report ?? result;
    if (!list(report,"cells")) throw Error("The arena returned no comparison data.");
    renderReport(report);
    note(status, state.cells.length ? "Trials complete." : "No results returned.");
    if (!$("arena").hidden) $("results").scrollIntoView({block:"start"});
  });

  // Use the server's flags when provided. Otherwise retain all tied points on the frontier.
  function comparison(cells) {
    const useMean = cells.some(c => num(c.mean_cost_usd) != null);
    const costLabel = useMean ? "Mean cost per trial" : "Cost / verified pass";
    const rows = cells.map((c,i) => ({
      i, c, x:num(useMean ? c.mean_cost_usd : c.cost_per_verified_pass_usd),
      y:num(c.pass_at_1), best:c.pareto_optimal === true
    }));
    const plotted = rows.filter(p => p.c.valid_trials !== 0 && p.x != null && p.x >= 0 && p.y != null && p.y >= 0 && p.y <= 1)
      .sort((a,b) => a.x-b.x || b.y-a.y);
    if (!cells.some(c => typeof c.pareto_optimal === "boolean")) {
      let top = -1, cost = null;
      for (const p of plotted) {
        if (p.y > top || (p.y === top && p.x === cost)) {
          p.best = true;
          top = p.y;
          cost = p.x;
        }
      }
    }
    return {rows,plotted,costLabel};
  }
  function healthStatus(c) {
    const ok = c.oss_health_ok ?? c.oss_health?.ok;
    return ok == null ? "n/a" : ok ? "OK" : "Review";
  }
  function healthDetails(c) {
    const health = c.oss_health ?? c.oss_issues ?? c.oss_tool_health ?? c.tool_health ?? {};
    const fields = [
      ["Tool JSON errors",health.tool_json_errors ?? health.malformed_tool_json ?? c.tool_json_errors],
      ["Context truncation warnings",health.context_truncation_warnings ?? health.context_truncations ?? health.ollama_ctx_guarded ?? c.context_truncation_warnings],
      ["Error spin loops",health.error_spin_loops ?? health.spin_loops ?? c.error_spin_loops],
      ["Scope violations",health.scope_violations ?? c.scope_violations]
    ];
    $("details").innerHTML = `<div><h2>${esc(c.model)}</h2><p>${esc(c.harness)} · ${healthStatus(c)}</p></div>
      <dl>${fields.map(([label,value]) => `<div><dt>${label}</dt><dd>${esc(Array.isArray(value) ? value.length : value ?? "n/a")}</dd></div>`).join("")}</dl>
      ${fields.flatMap(([,v]) => Array.isArray(v) ? v : []).concat(array(health.warnings))
        .map(w => `<p>${esc(typeof w === "string" ? w : JSON.stringify(w))}</p>`).join("")}`;
    $("health").showModal();
  }
  function renderReport(report) {
    state.cells = list(report,"cells") || [];
    const {rows,plotted,costLabel} = comparison(state.cells);
    $("report-name").textContent = report.suite_name || "Comparison matrix";
    $("report-info").textContent = [report.task_count != null && integer(report.task_count) + " tasks",
      report.trials_k && "k = " + report.trials_k, rows.length + " combinations"].filter(Boolean).join(" · ");
    $("matrix").innerHTML = `<table class="matrix">
      <thead><tr><th>Harness</th><th>Model</th><th>Pass@1</th><th>Pass^k</th><th>Mean cost</th>
        <th>Cost / Verified Pass</th><th>Wrapper Overhead</th><th>Median Time</th><th>OSS Tool Health</th></tr></thead>
      <tbody>${rows.map(({i,c,y,best}) => `<tr class="${best ? "frontier" : ""}">
        <td>${esc(c.harness)}${c.recommended_winner ? '<br><strong class="ok-text">Recommended</strong>' :
          best ? '<br><small class="ok-text">Pareto optimal</small>' : ""}</td>
        <td>${esc(c.model)}</td>
        <td>${y == null ? "" : `<meter value="${y}" min="0" max="1"></meter>`}${pct(y)}</td>
        <td>${pct(c.pass_hat_k)}</td><td>${esc(usd(c.mean_cost_usd))}</td><td>${esc(usd(c.cost_per_verified_pass_usd))}</td>
        <td>${points(c.wrapper_tax_pct)}</td><td>${num(c.median_latency_ms) == null ? "n/a" : (c.median_latency_ms/1000).toFixed(2)+" s"}</td>
        <td><button class="health" data-cell="${i}">${healthStatus(c)} ›</button></td></tr>`).join("")}</tbody></table>`;
    labelCells($("matrix"));
    drawPlot(rows,plotted,costLabel);
    $("results").hidden = !rows.length;
    updateScorecard();
  }

  function drawPlot(rows,plotted,costLabel) {
    $("point-key").innerHTML = rows.map(({c,i,best,x,y}) =>
      `<button data-cell="${i}"><span class="key ${best ? "best" : ""}">${i+1}</span>
        <span>${esc(c.harness)} · ${esc(c.model)}<br><small>${pct(y)} · ${esc(usd(x))}</small></span></button>`).join("");
    if (!plotted.length) {
      $("plot").textContent = "The chart needs a valid trial with both cost and Pass@1.";
      return;
    }
    const w = Math.max(290,Math.min(820,$("plot").clientWidth || 640));
    const max = plotted.at(-1).x * 1.05 || 1;
    const x = p => 57 + p / max * (w-98), y = p => 252 - 209 * p;
    const nx = w < 470 ? 2 : 4;
    const ticks = Array.from({length:nx+1},(_,i) => max * i/nx);
    const frontier = plotted.filter(p => p.best).map(p => x(p.x) + "," + y(p.y)).join(" ");
    // Local models often tie at zero cost. Keep every combination in the key.
    const groups = new Map();
    for (const p of plotted) {
      const key = p.x + "," + p.y;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(p);
    }
    $("plot").innerHTML = `<svg viewBox="0 0 ${w} 320" role="img" aria-label="Pass@1 by ${costLabel}">
      <text x="4" y="15">Pass@1</text>
      ${[0,.25,.5,.75,1].map(t => `<path d="M57 ${y(t)} H${w-40}" stroke="#dedcd3"/>
        <text x="41" y="${y(t)+4}" text-anchor="end">${t*100}%</text>`).join("")}
      ${ticks.map(t => `<text x="${x(t)}" y="284" text-anchor="middle">${esc(usd(t))}</text>`).join("")}
      <text x="${w/2}" y="313" text-anchor="middle">${costLabel}</text>
      ${frontier ? `<polyline points="${frontier}" fill="none" stroke="#008453" stroke-width="2"/>` : ""}
      ${[...groups.values()].map(group => {
        const p = group[0], label = group.length > 1 ? "×" + group.length : p.i+1;
        const names = group.map(v => v.c.harness + " · " + v.c.model).join("\n");
        return `<g transform="translate(${x(p.x)} ${y(p.y)})">
          <title>${esc(names)} · ${pct(p.y)} · ${esc(usd(p.x))}</title>
          <circle r="14" fill="${p.best ? "#00ad68" : "#9ddcf6"}" stroke="#171715"/>
          <text y="4.5" text-anchor="middle" style="fill:#171715">${label}</text></g>`;
      }).join("")}</svg>`;
  }
  new ResizeObserver(() => {
    if ($("plot").clientWidth && state.cells.length) {
      const {rows,plotted,costLabel} = comparison(state.cells);
      drawPlot(rows,plotted,costLabel);
    }
  }).observe($("plot"));

  let previewRequest = 0;
  async function updateScorecard() {
    const request = ++previewRequest;
    const url = $("theme").value === "paper" ? "/api/scorecard.svg?theme=paper" : "/api/scorecard.svg?theme=obsidian";
    $("download").href = url;
    $("scorecard").hidden = true;
    $("preview-note").hidden = false;
    $("preview-note").textContent = "Loading scorecard…";
    // Keep exported SVG out of the page DOM and discard stale responses after a theme change.
    try {
      const response = await fetch(url,{cache:"no-store"});
      if (!response.ok) throw Error();
      const svg = await response.blob();
      if (request !== previewRequest) return;
      const image = $("scorecard");
      if (image.src) URL.revokeObjectURL(image.src);
      image.src = URL.createObjectURL(svg);
    } catch {
      if (request === previewRequest) $("scorecard").onerror();
    }
  }
  $("scorecard").onload = () => {
    $("scorecard").hidden = false;
    $("preview-note").hidden = true;
  };
  $("scorecard").onerror = () => {
    $("preview-note").textContent = state.cells.length ? "Scorecard unavailable. Try refreshing the workspace." :
      "Run the matrix to preview the latest scorecard.";
  };
  $("theme").onchange = updateScorecard;

  // Rules A/B. Keep token counts separate from currency and label the comparison base.
  function ruleList(title, rules) {
    return `<div class="panel pad stack"><h2>${title}</h2><ul>${array(rules).map(r => {
      if (typeof r === "string") return `<li>${esc(r)}</li>`;
      return `<li><strong>${esc(r.title || r.heading || r.section || r.rule || r.name || r.text)}</strong>
        <p>${esc(r.reason || r.recommendation)}</p></li>`;
    }).join("") || "<li>None reported</li>"}</ul></div>`;
  }
  function renderRules(r) {
    const rows = [
      ["Baseline (--bare)",r.baseline ?? r.bare ?? {}],
      ["Current File",r.current ?? r.current_file ?? {}],
      ["Optimized File",r.optimized ?? r.optimized_file ?? {}]
    ];
    const tokens = v => num(v.tokens ?? v.total_tokens ?? v.mean_tokens ?? v.token_cost);
    const base = tokens(rows[0][1]);
    $("rule-results").innerHTML = `<div class="panel scroll" role="region" aria-label="Rules comparison" tabindex="0">
      <table><thead><tr><th>Context</th><th>Verified pass rate</th><th>Est. tokens</th>
      <th>Token delta vs baseline</th><th>Mean cost</th><th>Cost delta vs baseline</th></tr></thead><tbody>${rows.map(([name,v],i) => {
        const count = tokens(v);
        const delta = count != null && base != null ? count-base : num(v.token_delta ?? v.token_cost_delta);
        const diff = delta != null ? (delta > 0 ? "+" : "") + integer(delta) : points(v.token_delta_pct);
        const cost = num(v.cost_usd ?? v.mean_cost_usd);
        const bare = num(rows[0][1].cost_usd ?? rows[0][1].mean_cost_usd);
        const change = cost == null || bare == null ? null : cost - bare;
        const costDelta = change == null ? "n/a" : (change > 0 ? "+" : change < 0 ? "-" : "") + usd(Math.abs(change));
        return `<tr><td>${name}</td><td>${pct(v.pass_rate ?? v.pass_at_1 ?? v.verified_pass_rate)}</td>
          <td>${integer(count)}</td><td>${i ? diff : "Reference"}</td>
          <td>${esc(usd(cost))}</td><td>${i ? esc(costDelta) : "Reference"}</td></tr>`;
      }).join("")}</tbody></table></div>
      <div class="two">
        ${ruleList("Dead or bloated sections to prune",r.prune ?? r.prune_sections ?? r.sections_to_prune ??
          [...array(r.dead_sections),...array(r.bloated_sections)])}
        ${ruleList("Net-positive steering rules to keep",r.keep ?? r.keep_sections ?? r.rules_to_keep ?? r.positive_rules)}
      </div>`;
    labelCells($("rule-results"));
    $("rule-results").hidden = false;
  }
  submit("optimize","Running the baseline and both rules files…",async status => {
    const rules_path = $("rules-path").value.trim(), harness = $("rule-harness").value, model = $("rule-model").value.trim();
    if (!rules_path || !model || !harness) throw Error("Enter a rules path, a harness and a model.");
    $("rule-results").hidden = true;
    const data = await api("/api/rules/optimize", {rules_path,harness,model});
    renderRules(data.report ?? data);
    note(status,"A/B test complete.");
  });

  // Paint the bootstrap immediately. Independently loaded lists override summary data.
  function populate(data) {
    if (Array.isArray(data.sources) && !dirty && !sourceBusy) renderSources(data.sources);
    if (Array.isArray(data.sessions)) renderSessions(data.sessions,selected("sessions"));
    if (Array.isArray(data.tasks)) renderTasks(data.tasks);
    if (Array.isArray(data.harnesses)) renderHarnesses(data.harnesses);
    if (Array.isArray(data.models)) renderModels(data.models);
    const report = data.arena_report ?? data.latest_report ?? data.report ?? data;
    if (Array.isArray(report.cells)) renderReport(report);
  }
  async function refresh() {
    syncing = true;
    sourceStats();
    note($("connection-error"));
    $("connection").textContent = "Connecting";
    $("connection").classList.remove("online");
    const keys = ["overview","sources","tasks","harnesses"];
    const responses = await Promise.allSettled([
      api("/api/overview"), api("/api/sources"), api("/api/tasks"), api("/api/harnesses")
    ]);
    const errors = [], data = {...responses[0].value};
    responses.forEach((result,i) => {
      if (result.status === "rejected") errors.push(keys[i] + " (" + result.reason.message + ")");
      else if (i) {
        const items = list(result.value, keys[i]);
        if (items) data[keys[i]] = items;
      }
    });
    populate(data);
    syncing = false;
    sourceStats();
    $("connection").textContent = errors.length ? "Limited data" : "Local workspace";
    $("connection").title = $("connection").textContent;
    $("connection").classList.toggle("online", !errors.length);
    if (errors.length) note($("connection-error"),"Could not refresh " + errors.join(", ") + ". Check the Habit server and retry.",true);
  }
  $("refresh").onclick = refresh;
  show("sources",false);
  populate({sources:[],sessions:[],tasks:[],harnesses:builtins,models:[],...boot});
  if (boot.out_dir) $("out-dir").value = boot.out_dir;
  refresh();
})();
</script>
</body>
</html>
"""
