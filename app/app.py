"""OnTarget - Diet Optimizer, as a Shiny for Python app that runs in the browser.

This is a UI port of the Streamlit app at github.com/AlkaneX/OnTarget-DietOptimizer
(commit b5d43a7, 14 September 2026). `data.py`, `scoring.py`, `optimize.py` and
`viz.py` are byte-for-byte copies of that repository: no guideline rule, scoring
formula or solver constraint was rewritten here. Only the page framework changed,
so every number this app shows comes from the same code as the Streamlit version.

Why a port at all: ShinyLive compiles the whole app to WebAssembly (Pyodide), so
the finished site is static files. There is no Python server, nothing to deploy to
Streamlit Cloud, and a reader can open it from a folder or any static host.

Three Streamlit mechanisms have no equivalent in the browser and are rebuilt here:
  * st.session_state   -> reactive.value (diet, solver amounts, optimizer banner)
  * st.cache_data      -> a plain dict memo on the solve, keyed the same way
  * st.context.headers -> the page reports its own width, because a browser-only
                          app cannot read the request's User-Agent to spot a phone
"""

from __future__ import annotations

import html as _html
import json
import re
import textwrap

import pandas as pd
from shiny import App, reactive, render, ui

import data
import scoring
import viz
import optimize


# plotly.js is loaded once in the page head; every figure is then embedded as
# plain HTML. This avoids shinywidgets/ipywidgets, which would pull a large extra
# stack into Pyodide for no gain here.
PLOTLY_JS = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"

# Tolerance for "at the bound" (binding) detection - suppresses floating-point dust.
BIND_TOL = 1e-6

# Chart toolbar: no zoom tools (the magnifier icon) on any chart. Download and
# full screen stay; in full screen the round charts resize to fit the device.
CHART_CONFIG = {
    "modeBarButtonsToRemove": ["zoom2d", "pan2d", "select2d", "lasso2d",
                               "zoomIn2d", "zoomOut2d", "autoScale2d",
                               "resetScale2d"],
    "displaylogo": False,
    "responsive": True,
}

# Menu labels are "full name (abbreviation)"; the values are the short internal
# names optimize.py matches on. Referenced via these constants (never re-typed as
# literals) so a label edit cannot silently desync from the lookups below.
LBL_DRI = "Dietary Reference Intakes (DRI)"
LBL_HEI = "Healthy Eating Index (HEI)"
LBL_HDB = "Healthy Diet Basket (HDB)"
GUIDELINE_CHOICES = {
    LBL_DRI: "DRI",
    LBL_HEI: "HEI 2020",
    LBL_HDB: optimize.HDB_WITH_DIVERSITY,
}
NONE_LABEL = "—"                       # an unused menu
OPT_OPTS = [NONE_LABEL] + list(GUIDELINE_CHOICES)
RANK_LABELS = ["Choose one criterion",
               "Choose another criterion (optional)",
               "Choose a third criterion (optional)"]

# Charts shown by default (and after each calculation): Comparison across Criteria
# and List of Food Items.
CHART_KEYS = [
    ("chk_cmp", "Comparison across Criteria", True),
    ("chk_cal", "Calories", False),
    ("chk_hei", "HEI", False),
    ("chk_dri", "DRI", False),
    ("chk_hdb", "HDB", False),
    ("chk_comp", "List of Food Items", True),
]

PHONE_MAX_PX = 640          # same breakpoint the Streamlit app's phone CSS uses


# --------------------------------------------------------------- data load ----
# Food data and the DRI / HEI guideline definitions all come from the data/
# folder via data.py. There is no upload option, exactly as in the live app.
CATALOG = data.load_catalog()
DRI = data.load_dri("female")
HEI_BOUNDS = data.load_hei_bounds()
PRICES = data.load_prices()
CAL_TARGET = float(DRI["Energy"][0])

_SOLVE_CACHE: dict = {}


def solve_criteria(ordered: tuple, cal_target_kcal: float):
    """Cheapest diet meeting a SET of criteria, memoized like st.cache_data.

    `ordered` is already normalised by optimize.canonical_criteria, so every
    ordering of the same criteria shares ONE entry and returns the identical diet.
    """
    key = (ordered, round(cal_target_kcal, 6))
    if key not in _SOLVE_CACHE:
        _SOLVE_CACHE[key] = optimize.optimize_criteria(
            list(ordered), catalog=CATALOG, prices_df=PRICES,
            hei_bounds=HEI_BOUNDS, dri=DRI, calorie_target=cal_target_kcal,
        )
    return _SOLVE_CACHE[key]


# ----------------------------------------------------------------- helpers ----
def slug(name: str) -> str:
    """Stable, HTML-id-safe token for a food name (input ids are per food)."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_") or "food"


def wrap_axis_labels(fig, width: int = 13):
    """Put long axis labels onto two or three short lines."""
    for tr in fig.data:
        if getattr(tr, "theta", None) is not None:
            tr.theta = ["<br>".join(textwrap.wrap(str(t), width=width)) or str(t)
                        for t in tr.theta]
    return fig


def phone_round(fig):
    """On a phone, every round chart (full-size sections and the comparison view)
    gets exactly the same layout, so all of them are drawn at the same size and as
    wide as the screen allows: wrapped labels, small side margins, the same top
    margin whether or not the chart has a title, and the same height."""
    wrap_axis_labels(fig)
    has_title = bool(fig.layout.title.text)
    fig.update_layout(height=450, margin=dict(l=62, r=62, t=80, b=30),
                      font=dict(size=9))
    if has_title:
        fig.update_layout(title_font_size=12, title_x=0.5, title_xanchor="center")
    fig.update_polars(angularaxis_tickfont_size=8)
    return fig


def round_fig(fig, phone: bool):
    """Round chart shown full-size in its own section."""
    return phone_round(fig) if phone else fig


def compact_fig(fig, phone: bool):
    """Shrink a round chart to fit one of three side-by-side columns. All three get
    the same margins, height and label size, so they are drawn equally big. The
    chart's own title is dropped (its score is shown above it instead). On a phone
    the columns stack, so it uses the shared full-width phone layout."""
    if phone:
        fig.layout.title = {}
        return phone_round(fig)
    wrap_axis_labels(fig)
    # Reset the title completely. Leaving a styled title with no text makes
    # Plotly print the word "undefined" above the chart.
    fig.layout.title = {}
    fig.update_layout(height=320, margin=dict(l=55, r=55, t=30, b=30),
                      font=dict(size=9))
    fig.update_polars(angularaxis_tickfont_size=8)
    return fig


def with_title(fig, text: str):
    """Give a chart a centred title; line breaks in `text` become new lines."""
    fig.update_layout(title=dict(text=text.replace("\n", "<br>"), font=dict(size=14)))
    return fig


def black_text(fig):
    """Draw every piece of chart text (titles, axis and hover labels) in black."""
    fig.update_layout(font=dict(color="#000000"))
    # Color the title only if the chart HAS one. Styling an empty title makes
    # Plotly print the word "undefined" where the title would be.
    if fig.layout.title.text:
        fig.update_layout(title_font=dict(color="#000000"))
    fig.update_polars(angularaxis_tickfont_color="#000000")
    return fig


def fig_html(fig, fit: str = "") -> ui.HTML:
    """Plotly figure -> embeddable HTML (plotly.js comes from the page head).

    Each chart sits in its own scroll box: a round chart whose outermost axis
    labels reach past its drawing area would otherwise widen the whole page and
    leave the body scrolling sideways.
    """
    # fit="round" marks a round comparison chart. Its height comes from CSS (a
    # share of its column's width, see .chart-wrap[data-fit="round"]), so it
    # grows when it has a whole row to itself. The figure carries no height of
    # its own: Plotly then draws it at the CSS height the first time, instead
    # of drawing it small and being resized a moment later.
    if fit:
        fig.update_layout(height=None, autosize=True)
        default_height = "100%"
    else:
        default_height = f"{fig.layout.height or 420}px"
    inner = fig.to_html(full_html=False, include_plotlyjs=False,
                        default_height=default_height, config=CHART_CONFIG)
    attr = f' data-fit="{fit}"' if fit else ""
    return ui.HTML(f'<div class="chart-wrap"{attr}>{inner}</div>')


def table_html(rows, sizer_rows=None) -> ui.HTML:
    """Table whose columns are just wide enough for their contents, every cell
    aligned left. Wide tables scroll sideways instead of squeezing their text.

    `sizer_rows` (optional) are extra rows rendered INVISIBLY (visibility:
    collapse): they take no space but still size the columns. Passing the same
    sizer rows to several tables gives them identical column widths.
    """
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df = df.astype(str)
    esc = _html.escape
    # Each header is a sort button (see TABLE_SORT_JS): click for ascending
    # (A to Z, small to large), click again for descending.
    head = "".join(f'<th title="Click to sort" tabindex="0">{esc(c)}'
                   '<span class="sort-mark"></span></th>' for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in row) + "</tr>"
                   for row in df.values.tolist())
    for srow in (sizer_rows or []):
        body += ('<tr class="sizer">'
                 + "".join(f"<td>{esc(str(srow.get(c, '')))}</td>" for c in df.columns)
                 + "</tr>")
    return ui.HTML(f'<div class="fit-table"><table><thead><tr>{head}</tr></thead>'
                   f"<tbody>{body}</tbody></table></div>")


def flag(label: str, good: str) -> str:
    """Prefix a status label: target emoji when it equals `good`, warning otherwise."""
    return f"\U0001F3AF {label}" if label == good else f"⚠️ {label}"


def dri_status(direction: str) -> str:
    """DRI status label with a capital first letter: Adequate / Deficient / Excessive."""
    return "Adequate" if direction == "ok" else str(direction).capitalize()


def hei_direction(score: float, max_score: float, component_type: str) -> str:
    """What would raise this HEI-2020 component's score, from its scoring type."""
    if max_score and score >= max_score - 1e-6:
        return "On target"
    if component_type == "adequacy_ratio":
        return "Less saturated fat or more unsaturated fat"
    if component_type.startswith("moderation"):
        return "Reduce intake"
    return "Need more"


def plain_number(x, digits: int = 2) -> str:
    """Round to `digits` places; whole numbers lose the trailing '.0' (2330.0 -> 2330)."""
    v = round(float(x), digits)
    return str(int(v)) if v == int(v) else f"{v:.{digits}f}".rstrip("0").rstrip(".")


def dot_legend(items) -> ui.HTML:
    """One legend line above a chart: a colored dot before each description."""
    parts = [f'<span class="dot-item"><span style="color:{c}; font-size:1.2rem; '
             f'-webkit-text-stroke:0.6px rgba(0,0,0,0.55);">&#9679;</span> '
             f'{_html.escape(t)}</span>'
             for c, t in items]
    return ui.HTML('<div class="dot-legend">' + "; ".join(parts) + "</div>")


def metric(label: str, value: str, delta: str = "") -> ui.Tag:
    """One headline indicator: large plain value, no box, not bold (as in the app)."""
    return ui.tags.div(
        ui.tags.div(label, class_="metric-label"),
        ui.tags.div(value, class_="metric-value"),
        ui.tags.div(delta, class_="metric-delta"),
        class_="metric",
    )


def note(kind: str, *children) -> ui.Tag:
    """Streamlit's st.success / st.warning / st.info / st.error boxes."""
    return ui.tags.div(*children, class_=f"note note-{kind}")


def section_title(text: str) -> ui.Tag:
    return ui.tags.h3(text, class_="section-title")


def expander(title: str, *children, open_: bool = False) -> ui.Tag:
    """Streamlit's st.expander, as a native <details> block."""
    return ui.tags.details(
        ui.tags.summary(title), ui.tags.div(*children, class_="exp-body"),
        open="open" if open_ else None, class_="exp",
    )


# A browser-only app has no request headers, so the PAGE reports its own width and
# the server lays the round charts out for a phone below 640 px - the same
# breakpoint, and the same chart layout, the Streamlit app picks from the
# User-Agent string.
VIEWPORT_JS = """
(function () {
  // The server only uses the width to choose the phone or the desktop chart
  // layout, and every report redraws all the charts. So report once, and after
  // that only when the window crosses that boundary. (bslib fires a synthetic
  // window "resize" whenever a chart changes height; reporting on each of those
  // redrew the charts, which changed their height again - an endless loop.)
  var lastPhone = null;
  function report() {
    if (window.Shiny && Shiny.setInputValue) {
      var phone = window.innerWidth <= __PHONE_MAX_PX__;
      if (phone === lastPhone) return;
      lastPhone = phone;
      Shiny.setInputValue('viewport_w', window.innerWidth, {priority: 'event'});
    }
  }
  document.addEventListener('shiny:connected', report);
  // Belt and braces: if that event already fired (or never does), keep trying
  // briefly until Shiny is ready, so the server always learns the width.
  var tries = 0;
  var poll = setInterval(function () {
    if (window.Shiny && Shiny.setInputValue) { report(); clearInterval(poll); }
    else if (++tries > 100) { clearInterval(poll); }
  }, 100);
  var t = null;
  window.addEventListener('resize', function () {
    clearTimeout(t);
    t = setTimeout(report, 250);
  });
})();
"""

# Plotly measures its container once, when the chart is first drawn. Shiny
# inserts these charts into a layout that is still settling, so a chart could be
# drawn wider than the column it ends up in: the three round charts of
# "Comparison across Criteria" were cut off, each with its own sideways
# scrollbar. This re-fits every chart to its box after the layout settles, and
# again whenever that box changes size (window resized, sidebar opened or
# closed, an expander opened).
CHART_FIT_JS = r"""
(function () {
  var timer = null;
  function fitAll() {            // debounced: a collapsing sidebar animates,
    clearTimeout(timer);         // and only the width it settles on matters
    timer = setTimeout(doFit, 150);
  }
  function fitRepeatedly() {
    // A chart is drawn by its own inline script, so it may not exist yet when
    // Shiny says the section is in the page. Re-fit a few times while the
    // charts appear; doFit is a no-op for anything already the right size.
    [0, 150, 400, 900, 1800, 3000].forEach(function (ms) {
      setTimeout(doFit, ms);
    });
  }
  function doFit() {
    if (!window.Plotly) return;
    var wraps = document.querySelectorAll('.chart-wrap');
    Array.prototype.forEach.call(wraps, function (w) {
      var d = w.querySelector('.plotly-graph-div');
      if (!d || d.offsetParent === null) return;   // inside a closed expander
      if (!d._fullLayout) return;                  // not drawn yet
      var target = w.clientWidth;
      if (!target) return;
      var upd = {};
      if (Math.abs(d._fullLayout.width - target) >= 1) upd.width = target;
      // A round comparison chart is as tall as its box, and CSS sizes the box
      // from the column's width: small in a three-column row, large when it
      // has the row to itself.
      if (w.getAttribute('data-fit') === 'round') {
        var h = w.clientHeight;
        if (h && Math.abs(d._fullLayout.height - h) >= 1) upd.height = h;
        // In a narrow column (three charts across inside an embedded frame)
        // the labels, margins and dots shrink with the chart, so the circle
        // keeps most of the space and no label is cut off at the edge.
        var small = target < 300;
        var side = small ? 52 : 55, tb = small ? 28 : 30, fs = small ? 7 : 8;
        var m = d._fullLayout.margin || {};
        if (m.l !== side || m.r !== side || m.t !== tb || m.b !== tb) {
          upd['margin.l'] = side; upd['margin.r'] = side;
          upd['margin.t'] = tb;   upd['margin.b'] = tb;
        }
        var pf = d._fullLayout.polar && d._fullLayout.polar.angularaxis.tickfont;
        if (pf && pf.size !== fs) upd['polar.angularaxis.tickfont.size'] = fs;
        var dot = small ? 8 : 12;
        if ((d.__dot || 12) !== dot) {
          d.__dot = dot;
          // Small chart: the "(5pt)" part of an HEI label goes on a line of
          // its own, so neighbouring labels at the top do not run together.
          var tr = d.data && d.data[0];
          if (tr && !d.__theta) d.__theta = tr.theta.slice();
          var theta = !d.__theta ? null : (small
            ? d.__theta.map(function (t) { return String(t).replace(' (', '<br>('); })
            : d.__theta);
          var st = {'marker.size': dot};
          if (theta) st.theta = [theta];
          try { Plotly.restyle(d, st); } catch (e) { }
        }
      }
      if (!Object.keys(upd).length) return;
      // An explicit width, rather than Plotly's own re-measure, so the chart
      // can only ever be exactly as wide as the box it sits in.
      try { Plotly.relayout(d, upd); } catch (e) { }
    });
  }
  var ro = window.ResizeObserver ? new ResizeObserver(fitAll) : null;
  function scan() {
    if (ro) {
      var wraps = document.querySelectorAll('.chart-wrap');
      // observe() ignores an element it is already watching.
      Array.prototype.forEach.call(wraps, function (w) { ro.observe(w); });
    }
    fitAll();
  }
  // Shiny inserts a whole section at once and each chart then draws itself, so
  // watch the document for new charts rather than trusting one event to be the
  // moment everything is ready. doFit does nothing to a chart already the right
  // size, so this settles after the last chart is drawn.
  if (window.MutationObserver) {
    new MutationObserver(scan).observe(document.documentElement,
                                       {childList: true, subtree: true});
  }
  document.addEventListener('shiny:value', fitRepeatedly);
  // <details> does not bubble its toggle event, so listen in the capture phase.
  document.addEventListener('toggle', fitAll, true);
  document.addEventListener('transitionend', fitAll, true);
  window.addEventListener('load', scan);
  window.addEventListener('resize', fitAll);
  // Last resort. A ResizeObserver only delivers while the page is rendering, so
  // a tab that was resized while in the background can come back with a chart
  // still at its old width. doFit costs a handful of property reads when
  // everything already fits, so checking occasionally is cheaper than the bug.
  setInterval(doFit, 2000);
})();
"""

# Click a column header to sort that table by the column: first click ascending
# (A to Z, or small to large), second click descending. A column whose cells are
# all numbers ($, %, commas ignored) sorts numerically; cells with no value go
# last either way. Invisible sizer rows stay at the bottom.
TABLE_SORT_JS = r"""
(function () {
  function num(t) {
    var c = t.replace(/[$,%\s]/g, '');
    if (c === '' || !/^[-+]?(\d+\.?\d*|\.\d+)$/.test(c)) return null;
    return parseFloat(c);
  }
  function sortBy(th) {
    var table = th.closest('table');
    if (!table || !th.closest('.fit-table')) return;
    var idx = Array.prototype.indexOf.call(th.parentNode.children, th);
    var dir = th.getAttribute('data-sort') === 'asc' ? 'desc' : 'asc';
    Array.prototype.forEach.call(th.parentNode.children, function (h) {
      h.removeAttribute('data-sort');
    });
    th.setAttribute('data-sort', dir);
    var body = table.tBodies[0];
    var rows = [], sizers = [];
    Array.prototype.forEach.call(body.rows, function (r) {
      (r.classList.contains('sizer') ? sizers : rows).push(r);
    });
    var keys = rows.map(function (r) {
      var t = r.cells[idx] ? r.cells[idx].textContent.trim() : '';
      return {row: r, text: t, n: num(t), blank: t === '' || t === '—'};
    });
    var numeric = keys.every(function (k) { return k.blank || k.n !== null; }) &&
                  keys.some(function (k) { return k.n !== null; });
    var sign = dir === 'asc' ? 1 : -1;
    keys.sort(function (a, b) {
      if (a.blank !== b.blank) return a.blank ? 1 : -1;
      if (numeric) return sign * (a.n - b.n);
      return sign * a.text.localeCompare(b.text, undefined,
                                         {numeric: true, sensitivity: 'base'});
    });
    keys.forEach(function (k) { body.appendChild(k.row); });
    sizers.forEach(function (r) { body.appendChild(r); });
  }
  document.addEventListener('click', function (e) {
    var th = e.target.closest ? e.target.closest('.fit-table th') : null;
    if (th) sortBy(th);
  });
  document.addEventListener('keydown', function (e) {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    var th = e.target.closest ? e.target.closest('.fit-table th') : null;
    if (th) { e.preventDefault(); sortBy(th); }
  });
})();
"""

# Columns behave as in a spreadsheet. A table that is wider than its space has
# its widest column(s) narrowed until it fits, and the text that no longer fits
# is simply cut off at the cell's edge (never wrapped). Drag the right edge of a
# column header to make that column wider or narrower; double-click the edge to
# fit the column to its longest entry. Hovering a cell shows its full text.
TABLE_RESIZE_JS = r"""
(function () {
  var MIN_W = 48;        // a dragged column can get this narrow
  var FIT_MIN_W = 110;   // automatic fitting never narrows a column below this
  function apply(table) {
    var st = table.__cols, total = 0;
    st.w.forEach(function (w, i) { st.cols[i].style.width = w + 'px'; total += w; });
    table.style.width = total + 'px';
  }
  function fit(table) {
    var st = table.__cols;
    if (!st || st.user) return;          // the reader set widths: keep them
    var box = table.parentNode.clientWidth;
    if (!box) return;
    var w = st.nat.slice();
    var over = w.reduce(function (a, b) { return a + b; }, 0) - box;
    for (var k = 0; k < w.length && over > 0.5; k++) {
      var i = w.indexOf(Math.max.apply(null, w));
      var cut = Math.min(over, Math.max(0, w[i] - FIT_MIN_W));
      if (cut <= 0) break;
      w[i] -= cut; over -= cut;
    }
    st.w = w;
    apply(table);
  }
  function setup(table) {
    if (table.__cols || table.offsetParent === null) return;   // done, or hidden
    var ths = table.tHead ? table.tHead.rows[0].cells : [];
    if (!ths.length) return;
    // Natural widths, measured before the layout is fixed.
    var nat = Array.prototype.map.call(ths, function (th) {
      return Math.ceil(th.getBoundingClientRect().width);
    });
    var group = document.createElement('colgroup'), cols = [];
    Array.prototype.forEach.call(ths, function (th, i) {
      var c = document.createElement('col');
      group.appendChild(c); cols.push(c);
      var grip = document.createElement('span');
      grip.className = 'col-grip';
      grip.title = 'Drag to resize; double-click to fit';
      grip.setAttribute('data-col', i);
      th.appendChild(grip);
    });
    table.insertBefore(group, table.firstChild);
    Array.prototype.forEach.call(table.querySelectorAll('tbody td'), function (td) {
      td.title = td.textContent;
    });
    table.__cols = {nat: nat, w: nat.slice(), cols: cols, user: false};
    table.classList.add('sized');
    fit(table);
  }
  var timer = null;
  function scan() {
    clearTimeout(timer);
    timer = setTimeout(function () {
      var tables = document.querySelectorAll('.fit-table table');
      Array.prototype.forEach.call(tables, function (t) {
        if (t.__cols) fit(t); else setup(t);
      });
    }, 60);
  }
  if (window.MutationObserver) {
    new MutationObserver(scan).observe(document.documentElement,
                                       {childList: true, subtree: true});
  }
  window.addEventListener('load', scan);
  window.addEventListener('resize', scan);
  document.addEventListener('toggle', scan, true);
  document.addEventListener('transitionend', scan, true);

  // Dragging a column edge.
  var drag = null;
  document.addEventListener('pointerdown', function (e) {
    var grip = e.target.closest ? e.target.closest('.col-grip') : null;
    if (!grip) return;
    var table = grip.closest('table');
    if (!table || !table.__cols) return;
    var i = +grip.getAttribute('data-col');
    drag = {table: table, i: i, x: e.clientX, w: table.__cols.w[i]};
    document.body.classList.add('col-resizing');
    try { grip.setPointerCapture(e.pointerId); } catch (err) { }
    e.preventDefault();
  });
  document.addEventListener('pointermove', function (e) {
    if (!drag) return;
    var st = drag.table.__cols;
    st.user = true;
    st.w[drag.i] = Math.max(MIN_W, Math.round(drag.w + e.clientX - drag.x));
    apply(drag.table);
  });
  function endDrag() {
    if (!drag) return;
    drag = null;
    document.body.classList.remove('col-resizing');
  }
  document.addEventListener('pointerup', endDrag);
  document.addEventListener('pointercancel', endDrag);
  // A click on the edge is never a request to sort the column.
  document.addEventListener('click', function (e) {
    if (e.target.closest && e.target.closest('.col-grip')) e.stopPropagation();
  }, true);
  document.addEventListener('dblclick', function (e) {
    var grip = e.target.closest ? e.target.closest('.col-grip') : null;
    if (!grip) return;
    var table = grip.closest('table');
    if (!table || !table.__cols) return;
    var i = +grip.getAttribute('data-col');
    table.__cols.user = true;
    table.__cols.w[i] = table.__cols.nat[i];
    apply(table);
  });
})();
"""

CSS = r"""
/* Black body text everywhere, matching the Streamlit theme's textColor. */
body, .bslib-page-sidebar { color: #000000; }
/* The sidebar's introduction shrinks with the window (vw = 1% of its width),
   like the indicators on the right, between 0.8rem and its full 1.05rem. */
.sidebar-intro { font-size: clamp(0.8rem, 1.2vw, 1.05rem); line-height: 1.5; }
@media (max-width: 767.98px) {
  /* Below this width the sidebar is a full-width overlay, not a narrow column. */
  .sidebar-intro { font-size: 0.95rem; }
}
/* The line under "Build a daily diet": same font as the paragraph below it. */
.sidebar-desc { margin: 0 0 0.6rem 0; font-weight: 400; }
.sidebar-intro ul { margin: 0.35rem 0 0.2rem 0; padding-left: 1.2rem; }
.byline { color: #000000; font-size: 0.9rem; line-height: 1.5; }
.byline a { text-decoration: underline; color: #000000; }
.rule { margin: 1.4rem 0 1.2rem 0; border: none; border-top: 1px solid rgba(0,0,0,0.25); }
h1.app-title { font-size: 2.1rem; font-weight: 700; margin: 0 0 0.6rem 0; }
.section-title { font-size: 1.5rem; font-weight: 600; margin: 0.2rem 0 0.6rem 0; }
.dot-legend { color: #000000; margin-bottom: 0.3rem; }
.dot-legend .dot-item { white-space: nowrap; }
.cmp-head b { white-space: nowrap; }

/* Headline indicators: large, plain, no box (the app un-boxed these). */
/* Always three across, each on one line: the text shrinks with the space it
   has (cqw = 1% of the row's width) instead of wrapping or stacking. */
.metric-row { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
              gap: 0.75rem; container-type: inline-size; }
.metric { padding: 0.2rem 0; white-space: nowrap; min-width: 0; }
.metric-label { font-size: clamp(0.7rem, 3.2cqw, 1.15rem); font-weight: 400; }
.metric-value { font-size: clamp(0.9rem, 4.8cqw, 2.3rem); font-weight: 400;
                line-height: 1.2; }
.metric-delta { font-size: clamp(0.62rem, 2.6cqw, 0.9rem); font-weight: 400;
                color: #333; }

/* Chart picker: the six criterion checkboxes. */
.chart-picker { display: flex; flex-wrap: wrap; column-gap: 1.6rem; row-gap: 0;
                margin-bottom: 0.5rem; }
.chart-picker .shiny-input-container { width: auto; margin-bottom: 0; }
.chart-picker .form-check-label { font-size: 1.1rem; font-weight: 600;
                                  white-space: nowrap; }
.chart-picker .form-check { padding: 4px 0 4px 1.6em; margin-bottom: 0; }

/* Tables size to their contents and scroll sideways rather than squeezing. */
.fit-table { overflow-x: auto; margin: 0.25rem 0 0.75rem 0; }
.fit-table table { border-collapse: collapse; width: auto; color: #000; }
.fit-table th, .fit-table td { text-align: left !important; white-space: nowrap;
  padding: 4px 14px 4px 6px; border-bottom: 1px solid rgba(0,0,0,0.12); }
.fit-table th { font-weight: 600; background: rgba(0,0,0,0.04); cursor: pointer;
                user-select: none; }
.fit-table th:hover { background: rgba(0,0,0,0.09); }
/* The sort triangle: faint until its column is the one sorted. */
.fit-table th .sort-mark { display: inline-block; margin-left: 0.35em;
                           font-size: 0.7em; opacity: 0.35; }
.fit-table th .sort-mark::after { content: "\25B2"; }
.fit-table th[data-sort] .sort-mark { opacity: 1; }
.fit-table th[data-sort="desc"] .sort-mark::after { content: "\25BC"; }
.fit-table tr.sizer { visibility: collapse; }
/* Spreadsheet-style columns (TABLE_RESIZE_JS): fixed widths, text cut off at
   the cell's edge, and a grip on each header's right edge to drag. */
.fit-table table.sized { table-layout: fixed; }
.fit-table table.sized th, .fit-table table.sized td {
  overflow: hidden; text-overflow: clip; }
/* A faint line between columns, so cut-off text does not run into its
   neighbour. */
.fit-table table.sized td { border-right: 1px solid rgba(0,0,0,0.12); }
.fit-table th { position: relative; }
.fit-table th .col-grip { position: absolute; top: 0; right: 0; bottom: 0;
  width: 9px; cursor: col-resize; touch-action: none;
  border-right: 2px solid rgba(0,0,0,0.18); }
.fit-table th .col-grip:hover { border-right-color: rgba(0,0,0,0.6); }
body.col-resizing { cursor: col-resize; user-select: none; }

/* Message boxes (st.success / warning / info / error). */
.note { padding: 0.65rem 0.9rem; border-radius: 0.4rem; margin: 0.5rem 0 0.9rem 0;
        border-left: 4px solid; }
.note-success { background: #e8f5e9; border-color: #2e7d32; }
.note-warning { background: #fff8e1; border-color: #f9a825; }
.note-info    { background: #e3f2fd; border-color: #1565c0; }
.note-error   { background: #fdecea; border-color: #c62828; }
.caption { color: #000; font-size: 0.86rem; margin: 0.2rem 0 0.6rem 0; }

/* Expanders. */
.exp { border: 1px solid rgba(0,0,0,0.15); border-radius: 0.4rem;
       margin: 0.5rem 0 0.9rem 0; }
.exp > summary { cursor: pointer; padding: 0.55rem 0.8rem; font-weight: 600; }
.exp .exp-body { padding: 0 0.8rem 0.7rem 0.8rem; }

/* One row of the food cart: the gram box and its remove button. */
.gram-row { align-items: end; margin-bottom: 0.1rem; }
.gram-row .form-group, .gram-row .shiny-input-container { margin-bottom: 0.25rem; }
.cmp-head { min-height: var(--cmp-head-min, 4.6em); color: #000;
            line-height: 1.5; margin-top: var(--cmp-head-gap, 0); }
/* A chart is resized to its own box (see CHART_FIT_JS), so it never needs to
   scroll; hidden also keeps a stale scrollbar from reserving a strip of grey
   under each of the three comparison charts. */
.chart-wrap { overflow-x: hidden; max-width: 100%; }
/* The three comparison charts. A plain CSS grid, not ui.layout_columns: bslib
   applies layout_columns' column widths with JavaScript after the row is
   inserted, so for a moment the row is laid out as 2 columns. Plotly measures
   its box in that moment, draws each chart ~50% too wide, and CHART_FIT_JS then
   shrinks it — a visible jump to the right and back on every quantity change.
   CSS has the final widths the instant the row exists. The breakpoint matches
   the one layout_columns used, so phones still get one chart per row. */
.cmp-wrap { container-type: inline-size; }
/* Each chart's height is set here, from the width of its own column, so the
   space is already the right size before the chart is drawn and nothing below
   it moves when the charts are redrawn. */
.cmp-col { container-type: inline-size; min-width: 0; }
.chart-wrap[data-fit="round"] {
  /* About square in a narrow column, 320 px in a normal one, taller when a
     chart has the whole row. */
  height: clamp(200px, max(min(100cqw, 320px), 80cqw), 520px);
  overflow: hidden; }
/* The title and score above each chart shrink with their column, so they stay
   on their own lines and line up across the three charts. */
.cmp-col .cmp-head { font-size: clamp(0.72rem, 5.4cqw, 1rem); }
.chart-wrap[data-fit="round"] > div { height: 100%; }
.cmp-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1.5rem; margin-bottom: 1rem; }
/* The three charts stay side by side, so they can be compared at a glance, down
   to about 240 px each (the app embedded in a web page, with the sidebar open);
   CHART_FIT_JS shrinks their labels to match. Only below that is there one
   chart per row. The rule follows the width of the charts' own area, not of the
   window, so the sidebar counts. */
@container (max-width: 900px) {
  .cmp-grid { gap: 0.75rem; }
}
/* (.cmp-head sits inside its own column's container, so a container rule
   cannot reach it directly; the grid hands the values down instead.) */
@container (max-width: 740px) {
  .cmp-grid { grid-template-columns: minmax(0, 1fr);
              --cmp-head-min: 0; --cmp-head-gap: 0.6rem; }
}
/* A mid-sized window (or an embedded frame): a slimmer sidebar leaves the
   charts more room. */
@media (min-width: 768px) and (max-width: 1250px) {
  .bslib-sidebar-layout { --_sidebar-width: 300px !important; }
}
.fullsize-link[hidden] { display: none; }
@media (max-width: 767.98px) {
  .cmp-grid { grid-template-columns: minmax(0, 1fr);
              --cmp-head-min: 0; --cmp-head-gap: 0.6rem; }
}
body { overflow-x: clip; }

/* The sidebar stays on screen and scrolls on its own, so the food cart can be
   kept beside the charts while the page is scrolled. Only when the sidebar is a
   column next to the page; below 768 px it is an overlay and keeps its own
   behaviour. (body uses overflow-x: clip, not hidden: hidden would make body a
   scroll container and stop position: sticky from following the window.) */
@media (min-width: 768px) {
  .bslib-sidebar-layout > .sidebar {
    position: sticky; top: 0; align-self: start;
    height: 100vh; max-height: 100vh;
  }
  .bslib-sidebar-layout > .sidebar > .sidebar-content {
    height: 100%; overflow-y: auto; overscroll-behavior: contain;
    /* At the very top of the page the title bar pushes the sidebar's last
       60 px below the window; this keeps the last food row reachable. */
    padding-bottom: 4.5rem;
  }
}

/* Phone: the comparison columns stack and each chart gets the full width. */
@media (max-width: 640px) {
  h1.app-title { font-size: 1.6rem; }
  .cmp-head { min-height: 0; margin-top: 0.6rem; }
}
"""


# The published app, for the "open full size" link shown when it is embedded.
FULL_SIZE_URL = "https://wanqingxu-nutrition.github.io/OnTarget-ShinyLive/"
# ShinyLive always runs the app in a frame of its own page, so the app is
# embedded in someone else's page when that page is not the top window.
EMBED_JS = """
document.addEventListener('DOMContentLoaded', function () {
  var embedded = false;
  try { embedded = window.parent !== window.top; } catch (e) { embedded = true; }
  if (!embedded) return;
  var links = document.querySelectorAll('.fullsize-link');
  Array.prototype.forEach.call(links, function (el) { el.hidden = false; });
});
"""

# ---------------------------------------------------------------------- UI ----
app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.h3("Build a daily diet"),
        ui.tags.p("\U0001F3AF Manual selection or computerized choice of the lowest "
                  "cost diet meeting health criteria",
                  class_="sidebar-intro sidebar-desc"),
        ui.HTML(
            '<div class="sidebar-intro">'
            "This diet calculator offers a selection of 93 items sold by Stop &amp; "
            "Shop in December 2025. To build your diet, select one or more health "
            "criteria to display, and search for items to add and select the "
            "quantity desired. You can also use the optimizer to find the "
            "<b>lowest cost</b> set of foods that satisfy those criteria:"
            "<ul>"
            "<li>Essential nutrients based on <b>DRI</b></li>"
            "<li>Disease risks based on <b>HEI</b></li>"
            "<li>Dietary diversity based on <b>HDB</b></li>"
            "</ul></div>"
        ),
        # One menu per criterion. Which menu holds which criterion does NOT matter:
        # the picks are treated as an unordered set (optimize.canonical_criteria).
        *[
            ui.input_select(f"opt_rank_{i}", lbl, choices=OPT_OPTS,
                            selected=(LBL_HEI if i == 0 else NONE_LABEL))
            for i, lbl in enumerate(RANK_LABELS)
        ],
        # The HEI target only matters when the Healthy Eating Index is one of the
        # picks; the panel hides it otherwise without resetting the chosen value.
        ui.panel_conditional(
            " || ".join(f"input.opt_rank_{i} == '{LBL_HEI}'"
                        for i in range(len(RANK_LABELS))),
            ui.input_slider("opt_hei_target", "Healthy Eating Index (HEI) target score",
                            min=50, max=100, value=100, step=5),
        ),
        ui.input_action_button("solve", "Calculate the most affordable diet",
                               class_="btn-primary w-100"),
        ui.hr(),
        ui.output_ui("picker_ui"),
        ui.layout_columns(
            ui.input_action_button("add", "Add", class_="btn-outline-primary w-100"),
            ui.input_action_button("clear", "Clear all",
                                   class_="btn-outline-secondary w-100"),
            col_widths=[6, 6],
        ),
        ui.hr(),
        ui.output_ui("diet_editor"),
        width=380, open="desktop", title=None,
    ),
    ui.tags.h1("Nutritional Quality and Cost Calculator for Hypothetical Diets in Boston",
               class_="app-title"),
    ui.HTML(
        '<div class="byline">'
        "This calculator was built by Wanqing Xu, for use in teaching and research "
        "under the supervision of William Masters at the Friedman School of "
        "Nutrition at Tufts University.<br>"
        "Last revised: December 15, 2026. Contact: "
        '<a href="mailto:wanqing.xu@tufts.edu">wanqing.xu@tufts.edu</a> or '
        '<a href="mailto:william.masters@tufts.edu">william.masters@tufts.edu</a>'
        # Shown only when the app is embedded in another page (EMBED_JS).
        '<span class="fullsize-link" hidden><br>'
        f'<a href="{FULL_SIZE_URL}" target="_blank" rel="noopener">'
        "Open the calculator full size in a new tab ↗</a></span>"
        "</div>"
    ),
    ui.HTML('<hr class="rule">'),
    ui.output_ui("banner"),
    ui.output_ui("overview"),
    ui.output_ui("chart_picker"),
    ui.output_ui("sections"),
    ui.head_content(
        ui.tags.script(src=PLOTLY_JS),
        ui.tags.script(ui.HTML(
            VIEWPORT_JS.replace("__PHONE_MAX_PX__", str(PHONE_MAX_PX)))),
        ui.tags.script(ui.HTML(CHART_FIT_JS)),
        ui.tags.script(ui.HTML(EMBED_JS)),
        ui.tags.script(ui.HTML(TABLE_SORT_JS)),
        ui.tags.script(ui.HTML(TABLE_RESIZE_JS)),
        ui.tags.style(CSS),
    ),
    title="OnTarget - Diet Optimizer",
    window_title="Diet score & adequacy (HEI-2020)",
    fillable=False,
)


# ------------------------------------------------------------------ server ----
def server(input, output, session):
    # The diet is the single source of truth: an ordered mapping food -> grams/day.
    diet = reactive.value({})
    # Amounts that came from the solver are SHOWN rounded to whole grams; the diet
    # keeps the exact value so calories, cost and scores still match the solve.
    solver_foods = reactive.value(set())
    opt_meta = reactive.value(None)
    # Bumped whenever the diet is replaced programmatically, so the gram inputs are
    # rebuilt from the diet instead of keeping the values the browser still holds.
    ui_nonce = reactive.value(0)
    picker_nonce = reactive.value(0)
    _rm_registered: set[str] = set()

    def is_phone() -> bool:
        """Phone layout below 640 px. The probe reports a moment after the page
        connects, so treat "not reported yet" as desktop: reading the input
        unguarded would raise SilentException and leave every chart unrendered."""
        try:
            w = input.viewport_w()
        except Exception:
            return False
        return bool(w) and float(w) <= PHONE_MAX_PX

    # ---------------------------------------------------------- the criteria ---
    @reactive.calc
    def picks() -> list[str]:
        return [input[f"opt_rank_{i}"]() for i in range(len(RANK_LABELS))]

    @reactive.calc
    def ordered_priorities() -> tuple:
        """The selected criteria as an UNORDERED set: which menu a criterion sits in
        has no effect. canonical_criteria de-duplicates and sorts them into one
        fixed order, so "HEI then DRI" and "DRI then HEI" are the same request."""
        target = float(input.opt_hei_target())
        return optimize.canonical_criteria(
            (GUIDELINE_CHOICES[p], target if p == LBL_HEI else 0.0)
            for p in picks() if p != NONE_LABEL
        )

    @reactive.effect
    def _toggle_solve_button():
        # Nothing to solve with no criteria chosen.
        ui.update_action_button("solve", disabled=not ordered_priorities())

    @reactive.effect
    @reactive.event(input.solve)
    def _solve():
        crit = ordered_priorities()
        if not crit:
            return
        res = solve_criteria(crit, CAL_TARGET)
        if res.get("infeasible"):
            opt_meta.set({"infeasible": True,
                          "reason": res.get("reason", "unknown"),
                          "priorities": crit})
        else:
            solved = {k: float(v) for k, v in res["grams"].items()}
            diet.set(solved)
            solver_foods.set(set(solved))
            opt_meta.set({
                "priorities": crit,
                "applied": res.get("applied", []),
                "dropped": res.get("dropped", []),
                "notes": res.get("notes", []),
                "cost": res.get("cost", 0.0),
                "snapshot": dict(solved),
            })
            ui_nonce.set(ui_nonce.get() + 1)
        # After a solve, show the default charts again.
        for key, _lbl, default in CHART_KEYS:
            ui.update_checkbox(key, value=default)

    # ------------------------------------------------------- the food basket ---
    @render.ui
    def picker_ui():
        _ = picker_nonce()
        with reactive.isolate():
            chosen = set(diet())
        remaining = [""] + sorted((n for n in CATALOG["name"] if n not in chosen),
                                  key=str.lower)
        return ui.TagList(
            ui.HTML(f'<div class="caption">{len(CATALOG)} foods available. '
                    "Pick items and enter grams per day.</div>"),
            ui.input_select("food_picker", "Search / add food", choices=remaining,
                            selected="", multiple=False),
        )

    def _typed_diet() -> tuple[dict[str, float], set[str]]:
        """The diet with every gram box's current value folded in.

        A typed amount lives only in its input box until something writes it back.
        Adding or removing a food rebuilds every box from `diet`, so anything not
        folded in first is lost — every amount typed so far snaps back to the
        value the food was added with. A box still showing a solver amount keeps
        the exact amount (see `active`); a box the user changed stops being a
        solver amount.
        """
        with reactive.isolate():
            cur = dict(diet())
            sf = set(solver_foods())
            out = {}
            for name, exact in cur.items():
                exact = float(exact)
                shown = float(int(exact + 0.5)) if name in sf else exact
                try:
                    typed = float(input[f"g_{slug(name)}"]() or 0.0)
                except Exception:
                    typed = shown
                if abs(typed - shown) <= 1e-9:
                    out[name] = exact
                else:
                    out[name] = typed
                    sf.discard(name)
        return out, sf

    @reactive.effect
    @reactive.event(input.add)
    def _add():
        try:
            pick = input.food_picker()
        except Exception:
            pick = ""
        if not pick:
            return
        cur, sf = _typed_diet()
        # New foods start at 0 g and go to the TOP of the food cart list.
        diet.set({pick: 0.0, **{k: v for k, v in cur.items() if k != pick}})
        sf.discard(pick)
        solver_foods.set(sf)
        opt_meta.set(None)                     # the diet is now user-edited
        ui_nonce.set(ui_nonce.get() + 1)
        picker_nonce.set(picker_nonce.get() + 1)

    @reactive.effect
    @reactive.event(input.clear)
    def _clear():
        diet.set({})
        solver_foods.set(set())
        opt_meta.set(None)
        ui_nonce.set(ui_nonce.get() + 1)
        picker_nonce.set(picker_nonce.get() + 1)

    def _remove(name: str):
        cur, sf = _typed_diet()     # removing one food must not reset the others
        cur.pop(name, None)
        sf.discard(name)
        diet.set(cur)
        solver_foods.set(sf)
        opt_meta.set(None)                     # the diet is now user-edited
        ui_nonce.set(ui_nonce.get() + 1)
        picker_nonce.set(picker_nonce.get() + 1)

    def _ensure_remove_effect(name: str, s: str):
        """One remove-effect per food, registered the first time its row is drawn."""
        if s in _rm_registered:
            return
        _rm_registered.add(s)

        @reactive.effect
        @reactive.event(input[f"rm_{s}"], ignore_init=True)
        def _():
            _remove(name)

    @render.ui
    def diet_editor():
        _ = ui_nonce()
        with reactive.isolate():
            cur = dict(diet())
            sf = set(solver_foods())
        if not cur:
            return note("info", "No foods selected yet. Pick one above.")
        rows = []
        for name, exact in cur.items():
            s = slug(name)
            _ensure_remove_effect(name, s)
            shown = float(int(float(exact) + 0.5)) if name in sf else float(exact)
            rows.append(ui.layout_columns(
                ui.input_numeric(f"g_{s}", name, value=shown, min=0, step=10),
                ui.input_action_button(f"rm_{s}", "✕",
                                       class_="btn-sm btn-outline-secondary",
                                       title="remove"),
                col_widths=[9, 3], class_="gram-row",
            ))
        return ui.TagList(ui.h5("Diet (grams / day)"), *rows)

    @reactive.calc
    def active() -> dict[str, float]:
        """The diet as the charts see it: foods with more than 0 g, read from the
        gram inputs so a hand edit takes effect immediately.

        Solver amounts are DISPLAYED rounded to whole grams while the diet keeps the
        exact value, so a box still holding the number it was given counts as
        untouched and the exact amount is used. Reading the rounded number back
        would quietly re-score a different diet: the optimizer's HEI-100 solution
        scores 99.9 and drifts to 2330.3 kcal once every food is rounded, and the
        optimized-diet banner would claim the user had edited it.
        """
        _ = ui_nonce()
        cur = diet()
        sf = solver_foods()
        out = {}
        for name, exact in cur.items():
            exact = float(exact)
            shown = float(int(exact + 0.5)) if name in sf else exact
            try:
                typed = float(input[f"g_{slug(name)}"]() or 0.0)
            except Exception:
                typed = shown
            value = exact if abs(typed - shown) <= 1e-9 else typed
            if value > 0:
                out[name] = value
        return out

    # --------------------------------------------------------- the main view ---
    def _diet_matches(a: dict, b: dict, tol: float = 1e-6) -> bool:
        """True if two diets have the same foods and ~equal grams."""
        if a is None or b is None or set(a) != set(b):
            return False
        return all(abs(float(a[k]) - float(b.get(k, 0.0))) <= tol for k in a)

    @render.ui
    def banner():
        meta = opt_meta()
        if not meta:
            return None
        if meta.get("infeasible"):
            return note("error", ui.HTML(
                "❌ Optimizer could not meet the selected criteria: "
                f"{_html.escape(str(meta['reason']))} "
                "(the diet below is unchanged from before)."))
        short = {"DRI": "DRI", "HEI 2020": "HEI", optimize.HDB_WITH_DIVERSITY: "HDB"}
        targets = dict(meta.get("priorities", []))
        crit_str = ", ".join(
            short.get(nm, nm) + (f" (target {int(targets[nm])})" if nm == "HEI 2020" else "")
            for nm in targets
        )
        applied = [short.get(n, n) for n in meta.get("applied", [])]
        dropped = [short.get(n, n) for n in meta.get("dropped", [])]
        msg = f"\U0001F3AF <b>Optimized diet</b> — criteria: {_html.escape(crit_str)}. "
        if dropped:
            msg += (f"They cannot all be met at once. Met: <b>{', '.join(applied)}</b>; "
                    f"not met: <b>{', '.join(dropped)}</b>. ")
        else:
            msg += "All criteria met. "
        msg += f"Cost <b>${meta.get('cost', 0.0):.2f}/day</b>."
        pristine = _diet_matches(active(), meta.get("snapshot", {}))
        box = note("success", ui.HTML(msg)) if pristine else note(
            "warning", ui.HTML(msg + "<br><i>(You've since edited it in the sidebar "
                               "— the figures below reflect your edited diet.)</i>"))
        notes = [ui.HTML(f'<div class="caption">ℹ️ {_html.escape(str(n))}</div>')
                 for n in meta.get("notes", [])]
        return ui.TagList(box, *notes)

    @render.ui
    def overview():
        act = active()
        if not act:
            return note("info", "No diet yet. Build one in the left sidebar by adding "
                                "foods, or by using the \U0001F3AF optimizer.")
        kcal = scoring.total_calories(CATALOG, act)
        cost = scoring.total_cost(CATALOG, PRICES, act)
        # A plain 3-column grid, not ui.layout_columns, which stacks the three
        # indicators on a narrow page; these stay side by side at every width.
        return ui.tags.div(
            metric("Calories", f"{kcal:.0f} kcal", f"{kcal - CAL_TARGET:+.0f} vs target"),
            metric("Food Diversity", f"{len(act)} items"),
            metric("Cost", f"${cost:.2f} / day"),
            class_="metric-row",
        )

    @render.ui
    def chart_picker():
        if not active():
            return None
        return ui.TagList(
            ui.HTML('<hr class="rule">'),
            section_title("\U0001F4CA Charts to display"),
            ui.HTML('<div class="caption">Check or uncheck each criterion to show '
                    "its attributes</div>"),
            ui.tags.div(
                *[ui.input_checkbox(key, lbl, value=default)
                  for key, lbl, default in CHART_KEYS],
                class_="chart-picker",
            ),
        )

    @render.ui
    def sections():
        act = active()
        if not act:
            return None
        phone = is_phone()

        kcal = scoring.total_calories(CATALOG, act)
        totals = scoring.total_nutrients(CATALOG, act)
        adequacy = scoring.nutrient_adequacy(totals, DRI, rel_tol=BIND_TOL)
        hei_score, hei_comps, _dbg = scoring.compute_hei(CATALOG, act, HEI_BOUNDS)
        hdb = scoring.hdb_assessment(CATALOG, act)

        # DRI chart: calories are included with the nutrients. Energy is a target
        # (EER), so +/-5% counts as in-band; larger deviations push the dot out.
        cal_dev = (kcal - CAL_TARGET) / CAL_TARGET if CAL_TARGET else 0.0
        if cal_dev < -0.05:
            cal_dir, cal_sev = "deficient", min(1.0, abs(cal_dev) / 0.3)
        elif cal_dev > 0.05:
            cal_dir, cal_sev = "excessive", min(1.0, abs(cal_dev) / 0.3)
        else:
            cal_dir, cal_sev = "ok", 0.0
        dri_rows = [{
            "nutrient": "Energy", "unit": "kcal", "intake": kcal,
            "lower": CAL_TARGET, "upper": CAL_TARGET,
            "r": cal_sev, "severity": cal_sev, "direction": cal_dir,
        }] + adequacy
        # DRI score: the 21 nutrients with a lower bound (sodium has none), each
        # scored 0-100% of its lower bound and capped at 100% (as for HDB).
        dri_score = scoring.dri_mean_adequacy(adequacy)
        dri_score_text = (
            f"Adequate nutrients: {dri_score['n_adequate']} of {dri_score['n_components']}\n"
            f"Mean adequacy ratio: {100 * dri_score['mean_adequacy_ratio']:.1f} / 100%"
        )

        def checked(key: str, default: bool) -> bool:
            # The picker is drawn by another output, so on the first pass these
            # inputs may not exist yet; fall back to the default rather than
            # aborting the whole section render.
            try:
                return bool(input[key]())
            except Exception:
                return default

        show = {key: checked(key, default) for key, _l, default in CHART_KEYS}
        out = []
        if not any(show.values()):
            out.append(note("info", "Check at least one chart above to display it."))

        if show["chk_cmp"]:
            cols = []
            for title, score, fig in (
                ("Healthy Eating Index (HEI)",
                 f"Total score: {sum(hei_comps.values()):.1f} / 100",
                 viz.hei_anti_spider(hei_comps, HEI_BOUNDS)),
                ("Dietary Reference Intakes (DRI)",
                 dri_score_text,
                 viz.nutrient_anti_spider(dri_rows)),
                ("Healthy Diet Basket (HDB)",
                 f"Mean adequacy ratio: {100 * hdb['mean_adequacy']:.1f} / 100%",
                 viz.hdb_bullseye(hdb)),
            ):
                cols.append(ui.tags.div(
                    # Same header height in every column (DRI has 2 score lines), so
                    # the three charts start at the same level.
                    ui.HTML(f'<div class="cmp-head"><b>{_html.escape(title)}</b><br>'
                            + _html.escape(score).replace("\n", "<br>") + "</div>"),
                    fig_html(black_text(compact_fig(fig, phone)),
                             fit="" if phone else "round"),
                    class_="cmp-col",
                ))
            out += [ui.HTML('<hr class="rule">'),
                    section_title("Comparison across Criteria"),
                    ui.tags.div(ui.tags.div(*cols, class_="cmp-grid"),
                                class_="cmp-wrap")]

        if show["chk_cal"]:
            out += [ui.HTML('<hr class="rule">'), section_title("Calories"),
                    fig_html(black_text(viz.calorie_gauge(kcal, CAL_TARGET)))]

        if show["chk_hei"]:
            rows = []
            for name, max_sc, direction in data.HEI_COMPONENTS:
                sc = hei_comps.get(name, 0.0)
                mx = HEI_BOUNDS.get(name, {}).get("max_score", float(max_sc))
                rows.append({
                    "Component": name,
                    "Score": f"{sc:.1f}",
                    "Max": f"{mx:.0f}",
                    "% of max": f"{100 * sc / mx:.0f}%" if mx else "—",
                    "Direction to improve": flag(hei_direction(sc, mx, direction), "On target"),
                })
            out += [
                ui.HTML('<hr class="rule">'),
                section_title("Healthy Eating Index Components"),
                dot_legend([(viz.OK_COLOR, "Green dot: full score"),
                            (viz.EXCESSIVE_COLOR, "Red dot: 0 points")]),
                fig_html(black_text(round_fig(
                    viz.hei_anti_spider(hei_comps, HEI_BOUNDS), phone))),
                expander("HEI components in table view, based on HEI-2020",
                         table_html(rows)),
            ]

        if show["chk_dri"]:
            rows = []
            for r in adequacy:
                rows.append({
                    "Nutrient": f"{r['nutrient']} ({r['unit']})",
                    "Intake": plain_number(r["intake"]),
                    "Lower (RDA or AI)": "—" if r["lower"] is None else plain_number(r["lower"]),
                    "Upper (UL or CDRR)": "—" if r["upper"] is None else plain_number(r["upper"]),
                    "% of lower": "—" if not r["lower"] else f"{100 * r['intake'] / r['lower']:.0f}%",
                    "% of upper": "—" if not r["upper"] else f"{100 * r['intake'] / r['upper']:.0f}%",
                    "Status": flag(dri_status(r["direction"]), "Adequate"),
                })
            out += [
                ui.HTML('<hr class="rule">'),
                section_title("Dietary Reference Intake Components"),
                dot_legend([(viz.OK_COLOR, "Green dot: adequate"),
                            (viz.DEFICIENT_COLOR, "Blue dot: deficient"),
                            (viz.EXCESSIVE_COLOR, "Red dot: excessive")]),
                fig_html(black_text(round_fig(
                    with_title(viz.nutrient_anti_spider(dri_rows), dri_score_text), phone))),
                expander("DRI components in table view, based on the 2011 version",
                         table_html(rows)),
            ]

        if show["chk_hdb"]:
            out += [ui.HTML('<hr class="rule">'),
                    section_title("Healthy Diet Basket Components")]
            # Food-type diversity is enforced whenever the user picks the "with
            # diversity" variant, so the verdict is reported in every case.
            failing = [r for r in hdb["rows"] if not r["meets_diversity"]]
            if failing:
                out.append(note("warning", ui.HTML(
                    "⚠️ Minimum food-group diversity not met: "
                    + "; ".join(f"{_html.escape(r['group'])} ({r['n_items']}/"
                                f"{r['min_items']} food types)" for r in failing))))
            else:
                out.append(note("success",
                                "✅ Minimum food-group diversity met for all 6 groups."))
            if hdb["unclassified_kcal"] > 0:
                out.append(ui.HTML(
                    f'<div class="caption">Note: {hdb["unclassified_kcal"]:.0f} kcal '
                    f'({100 * hdb["excluded_share_of_diet"]:.1f}% of total diet energy) '
                    "from foods not mapped to an HDB group — shown in the "
                    "<b>Excluded foods</b> section below, but left out of the "
                    "6-group shares.</div>"))
            out += [
                dot_legend([
                    (viz.OK_COLOR, "Green dot: at or above the calorie target of this food group"),
                    (viz.EXCESSIVE_COLOR, "Red dot: no calorie intake from this food group"),
                ]),
                fig_html(black_text(round_fig(viz.hdb_bullseye(hdb), phone))),
            ]

            # ---- Items in each food group ----
            item_rows = {
                r["group"]: [{"Food": it["name"],
                              "Grams/day": f"{it['grams']:.1f}",
                              "kcal": f"{it['kcal']:.0f}"} for it in r["items"]]
                for r in hdb["rows"]
            }
            excl_rows = [{"Food": it["name"],
                          "Grams/day": f"{it['grams']:.1f}",
                          "kcal": f"{it['kcal']:.0f}"} for it in hdb["excluded_items"]]
            # The 3 longest entries of each column across ALL groups AND the excluded
            # foods, as invisible sizer rows, so every group's table and the
            # excluded-foods table share the same column widths.
            cols3 = ["Food", "Grams/day", "kcal"]
            all_rows = [row for rs in item_rows.values() for row in rs] + excl_rows
            longest = {c: sorted({row[c] for row in all_rows}, key=len, reverse=True)[:3]
                       for c in cols3}
            sizers = [{c: (longest[c][i] if i < len(longest[c]) else "") for c in cols3}
                      for i in range(3)]

            group_bits = [ui.HTML('<div class="caption">Diversity counts food types: '
                                  "foods with the same subgroup (e.g. two wheat foods) "
                                  "count as one type.</div>")]
            for r in hdb["rows"]:
                div = "✅" if r["meets_diversity"] else "⚠️ below min"
                group_bits.append(ui.HTML(
                    f"<p style='margin:0.6rem 0 0.2rem 0;'><b>{_html.escape(r['group'])}</b> "
                    f"— {r['current_kcal']:.0f} of {r['target_kcal']:.0f} kcal "
                    f"· {r['n_items']}/{r['min_items']} food types {div}</p>"))
                if r["items"]:
                    group_bits.append(table_html(item_rows[r["group"]], sizer_rows=sizers))
                else:
                    group_bits.append(ui.HTML('<div class="caption">— no foods in '
                                              "this group —</div>"))
            out.append(expander("Food items in each group", *group_bits, open_=True))

            # ---- Excluded foods (no HDB group) ----
            if hdb["excluded_items"]:
                ex_rows = [{
                    "Food": it["name"],
                    "Grams/day": f"{it['grams']:.1f}",
                    "kcal": f"{it['kcal']:.0f}",
                    "% of total diet energy":
                        f"{(100 * it['kcal'] / hdb['total_diet_kcal']) if hdb['total_diet_kcal'] > 0 else 0:.1f}%",
                } for it in hdb["excluded_items"]]
                excl_body = [
                    ui.HTML('<div class="caption">These foods carry an \'Exclude\' (or '
                            "unrecognized) HDB group label, so they contribute calories "
                            "to the diet but are left out of the six-group energy "
                            "shares.</div>"),
                    table_html(ex_rows, sizer_rows=sizers),
                ]
            else:
                excl_body = [note("success", "No excluded foods — every food maps "
                                             "to an HDB group.")]
            out.append(expander(
                f"Excluded foods — {hdb['unclassified_kcal']:.0f} kcal "
                f"({100 * hdb['excluded_share_of_diet']:.1f}% of total diet energy)",
                *excl_body, open_=bool(hdb["excluded_items"])))

            tbl = [{
                "Food group": r["group"],
                "Ideal % energy": f"{100 * r['ideal_share']:.1f}%",
                "Current % energy": f"{100 * r['current_share']:.1f}%",
                "Current kcal": f"{r['current_kcal']:.0f}",
                "Target kcal": f"{r['target_kcal']:.0f}",
                "% of target": f"{100 * r['pct_of_target']:.0f}%",
                "Food types": r["n_items"],
                "Min types": r["min_items"],
                "Diversity": "✅" if r["meets_diversity"] else "⚠️ below min",
            } for r in hdb["rows"]]
            out.append(expander("HDB components in table view, comparing the current "
                                "and ideal energy intake", table_html(tbl)))

        if show["chk_comp"]:
            pmap = dict(zip(PRICES["name"], PRICES["price_per_100g"]))
            # Energy is kcal per 100 g; the HDB group is the label from the food
            # group workbook: one of the six groups, or "Exclude".
            kcal_map = dict(zip(CATALOG["name"], CATALOG["Energy"]))
            grp_map = dict(zip(CATALOG["name"], CATALOG["hdb_group"]))
            rows = []
            for name, g in sorted(act.items(), key=lambda kv: -kv[1]):
                ppg = pmap.get(name, 0.0)
                kcal100 = float(kcal_map.get(name) or 0.0)
                group = (data.hdb_group_of(str(grp_map.get(name, "")), name)
                         or "Exclude")
                rows.append({
                    "Food": name,
                    "HDB food group": group,
                    "Grams/day": f"{g:.1f}",
                    "$/100g": f"${ppg:.2f}",
                    # A food with no calories has no cost per calorie.
                    "$/100 kcal": (f"${100 * ppg / kcal100:.2f}"
                                   if kcal100 > 0 else "—"),
                    "$/day": f"${ppg * g / 100:.2f}",
                })
            out += [ui.HTML('<hr class="rule">'), section_title("List of Food Items"),
                    table_html(rows)]

        return ui.TagList(*out)


app = App(app_ui, server)
