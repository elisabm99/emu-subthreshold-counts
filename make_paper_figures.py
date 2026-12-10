"""
Paper figures for the aggregation-network results (same content as
make_note_figures.py, restyled for the paper):

  * flux on the x axis in uJy everywhere (no bin numbers), panels labelled
    by their flux range;
  * sized for the JCAP text width, fonts as large as the paper text;
  * ticks on all four sides, pointing in, with minor ticks; plain numbers
    on log axes (1, 10, 100 rather than 10^0, 10^1, 10^2);
  * colour-blind-safe colours (Okabe & Ito), one colour per estimator and
    one per test set throughout; the aggregation network drawn strongest;
  * legends above the panels or in a spare panel, never over the data;
    shaded regions labelled in place; no figure titles (captions do that);
  * every figure saved as PDF (vector, for LaTeX) and PNG (300 dpi).

    python3 make_paper_figures.py           # writes figures_paper/figNN_*.pdf/.png

Run it in the folder where the training and heads were run, with the same
RADIO_* settings as the training (labels are read for the blind estimator):
    RADIO_LABELS, RADIO_LABEL_FORMAT, RADIO_TILE, RADIO_DATA
It reads (missing inputs: that figure is skipped):
    linear_tile_preds_<set>.npz, linear_map_preds_<set>.npz   (linear_fit_baseline.py)
    head_linear_preds_<set>.npz, head_posterior_preds_<set>.npz (run_head.py)
    aggregation_v3_history.json                                (stage-2 training)
RADIO_FIG_DIR: output folder name (default figures_paper).
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator, LogLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PKG = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('RADIO_DATA', os.path.dirname(PKG))
LAB = os.environ.get('RADIO_LABELS', 'npzs')
LAB = LAB if os.path.isabs(LAB) else os.path.join(DATA, LAB)
LABFMT = os.environ.get('RADIO_LABEL_FORMAT', 'catalogs')
TILE = int(os.environ.get('RADIO_TILE', '128'))
OUT = os.path.join(PKG, os.environ.get('RADIO_FIG_DIR', 'figures_paper'))
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ style
W = 6.1                      # JCAP text width [inch]
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['cmr10', 'Computer Modern Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
    'font.size': 10, 'axes.labelsize': 10.5, 'axes.titlesize': 10,
    'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'legend.fontsize': 9,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'xtick.major.size': 4.5, 'ytick.major.size': 4.5, 'xtick.minor.size': 2.3, 'ytick.minor.size': 2.3,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'axes.linewidth': 0.9,
    'lines.linewidth': 1.5, 'lines.markersize': 4.5, 'legend.frameon': False,
    'legend.handlelength': 1.8, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.04,
})

# Okabe & Ito colour-blind-safe palette
OI = dict(orange='#E69F00', sky='#56B4E9', green='#009E73', yellow='#F0E442',
          blue='#0072B2', verm='#D55E00', purple='#CC79A7', grey='#7a7a7a')
SETS = ['held-out', 'ROI', 'alt']
SC = {'held-out': OI['green'], 'ROI': OI['purple'], 'alt': OI['sky']}           # test sets
SM = {'held-out': 'o', 'ROI': 's', 'alt': '^'}
SN = {'held-out': 'held-out skies', 'ROI': 'ROI skies', 'alt': 'alternative-form skies'}
EST = {   # estimators: colour, marker, linestyle, linewidth, label
    'blind': (OI['grey'], 'o', ':', 1.3, 'blind (training geometric mean)'),
    'lin':   (OI['orange'], 's', '-', 1.4, 'linear fit on source histograms'),
    'net':   (OI['verm'], 'D', '-', 2.2, 'aggregation network (linear head)'),
    'post':  (OI['blue'], 'v', '--', 1.4, 'aggregation network (posterior head)'),
}
HELD = [5, 6, 17, 18, 25, 26, 41, 42, 51, 52]
TESTF = HELD + [200+j for j in HELD]
UJY = r'$\mu$Jy'


def P(name):
    return os.path.join(PKG, name)


def load(prefix):
    out = {}
    for s in SETS:
        f = P('%s_%s.npz' % (prefix, s))
        if not os.path.exists(f):
            return None
        out[s] = dict(np.load(f))
    return out


def saved(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, name + '.' + ext), dpi=300)
    plt.close(fig)
    print('  wrote', os.path.join(os.path.basename(OUT), name) + '.pdf/.png', flush=True)


def skip(fig, why):
    print('  skipped %s: %s' % (fig, why), flush=True)


le = lambda p, t: np.sqrt((np.log((np.maximum(p, 0)+1)/(t+1))**2).mean(0))   # log error


# ------------------------------------------------------------------ axes helpers
def _num(v, _=None):
    """plain numbers on log axes: 0.01, 0.1, 1, 10, 100, 1000; powers of ten beyond"""
    if v <= 0:
        return ''
    e = np.log10(v)
    if v >= 1e4 or v < 1e-3:
        if abs(e - round(e)) < 1e-6:
            return r'$10^{%d}$' % round(e)
        return ''
    if v >= 1:
        return '%d' % round(v)
    return ('%.3f' % v).rstrip('0').rstrip('.')


def nice_ticks(lo, hi, maxn=4):
    """'round' tick values inside [lo, hi] for a log axis"""
    for subs in [(1,), (1, 3), (1, 2, 5), (1, 1.5, 2, 3, 5, 7), (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8)]:
        t = [k*10.**n for n in range(int(np.floor(np.log10(lo)))-1, int(np.ceil(np.log10(hi)))+1)
             for k in subs]
        t = sorted(v for v in t if lo <= v <= hi)
        if len(t) >= 2:
            if len(t) > maxn:
                t = t[::int(np.ceil(len(t)/maxn))]
            return t
    return [lo, hi]


def logaxis(ax, axis, lo=None, hi=None, maxn=4):
    a = ax.xaxis if axis == 'x' else ax.yaxis
    if lo is not None:
        a.set_major_locator(FixedLocator(nice_ticks(lo, hi, maxn)))
    a.set_major_formatter(FuncFormatter(_num))
    a.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)*1.0, numticks=50))
    a.set_minor_formatter(NullFormatter())


def fluxaxis(ax, label=True):
    ax.set_xscale('log'); ax.set_xlim(EDGES[0]*0.92, EDGES[-1]*1.08)
    logaxis(ax, 'x')
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50]))
    if label:
        ax.set_xlabel(r'flux density $S$ [%s]' % UJY)


def inlay(ax, text, loc='ul', **kw):
    x, ha = (0.06, 'left') if loc[1] == 'l' else (0.94, 'right')
    y, va = (0.92, 'top') if loc[0] == 'u' else (0.08, 'bottom')
    if kw.pop('box', False):
        kw['bbox'] = dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.85)
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=kw.pop('fontsize', 9), zorder=5, **kw)


def label_end(ax, x, y, text, color, dx=1.06, **kw):
    """label a curve at its right end instead of a legend"""
    ax.text(x*dx, y, text, color=color, va='center', ha='left', fontsize=kw.pop('fontsize', 8.5), **kw)


def toplegend(fig, handles, ncol=2, pad=0.01):
    """legend centred just above the top row of axes (call after subplots_adjust)"""
    top = max(a.get_position().y1 for a in fig.axes if a.get_visible() and a.axison)
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, top + pad), ncol=ncol,
               columnspacing=1.4, handletextpad=0.5)


def outer_labels(fig, axs, xlab, ylab, dx=0.075, dy=0.055):
    """shared axis labels placed next to the actual (aspect-adjusted) axes"""
    vis = [a for a in axs if a.axison]
    for a in vis:
        a.apply_aspect()
    x0 = min(a.get_position().x0 for a in vis); x1 = max(a.get_position().x1 for a in vis)
    y0 = min(a.get_position().y0 for a in vis); y1 = max(a.get_position().y1 for a in vis)
    fig.text((x0+x1)/2, y0-dy, xlab, ha='center', va='top', fontsize=10.5)
    fig.text(x0-dx, (y0+y1)/2, ylab, ha='right', va='center', rotation=90, fontsize=10.5)


def free_y(ax, curves, x0=0.0, x1=1.0, cands=(0.92, 0.78, 0.64, 0.5, 0.36, 0.22, 0.08), halfh=0.08):
    """Axes-fraction height in [x0, x1] (axes fraction) where a text overlaps the fewest
    points of the given curves [(x, y) in data coordinates]; call after limits and scales."""
    to_ax = ax.transData + ax.transAxes.inverted()
    pts = []
    for x, y in curves:
        x, y = np.asarray(x, float), np.asarray(y, float)
        t = np.linspace(0, len(x) - 1, 20 * len(x))
        pts.append(to_ax.transform(np.column_stack([np.interp(t, np.arange(len(x)), x),
                                                    np.interp(t, np.arange(len(y)), y)])))
    pts = np.vstack(pts)
    inx = (pts[:, 0] >= x0) & (pts[:, 0] <= x1)
    hits = [np.sum(inx & (np.abs(pts[:, 1] - c) < halfh)) for c in cands]
    return cands[int(np.argmin(hits))]


def est_line(ax, key, x, y, **kw):
    c, m, ls, lw, lab = EST[key]
    return ax.plot(x, y, color=c, marker=m, ls=ls, lw=lw, ms=kw.pop('ms', 4.5 if key != 'net' else 5),
                   label=lab, zorder=3 if key == 'net' else 2, **kw)


def est_handle(key):
    c, m, ls, lw, lab = EST[key]
    return Line2D([], [], color=c, marker=m, ls=ls, lw=lw, label=lab)


def set_handle(s, line=True):
    return Line2D([], [], color=SC[s], marker=SM[s], ls='-' if line else 'none', label=SN[s])


# ------------------------------------------------------------------ labels and blind estimator
def tile_labels(i):
    if LABFMT == 'histograms':
        return np.load(f'{LAB}/histograms_{i}.npz')['histograms'].astype(float)
    BINS = np.load(f'{LAB}/histograms_1.npz')['bins_edges']
    d = np.load(f'{LAB}/allfluxes_{i}.npz')
    fl, px, py = d['fluxes'], d['pixx'], d['pixy']
    ta = np.clip(((px-1)//256).astype(int), 0, 19)
    tb = np.clip(((py-1)//256).astype(int), 0, 19)
    out = np.zeros((400, 10)); fb = np.digitize(fl, BINS)-1
    okk = (fb >= 0) & (fb < 10)
    np.add.at(out, (ta[okk]*20+tb[okk], fb[okk]), 1)
    return out


EDGES = np.load(f'{LAB}/histograms_1.npz')['bins_edges']*1e6       # [uJy]
XC = np.sqrt(EDGES[:-1]*EDGES[1:])                                  # bin centres [uJy]
NB = len(XC)


def brange(b):
    f = lambda v: ('%.2g' % v) if v < 10 else '%d' % round(v)
    return r'%s$-$%s %s' % (f(EDGES[b]), f(EDGES[b+1]), UJY)


labfile = lambda i: f'{LAB}/histograms_{i}.npz' if LABFMT == 'histograms' else f'{LAB}/allfluxes_{i}.npz'
TR = [i for i in list(range(65))+list(range(200, 257)) if i not in TESTF
      and os.path.exists(labfile(i)) and os.path.getsize(labfile(i)) > 0]
if os.path.exists(P('tile_features.npz')):           # same training maps as run_head.py
    keys = set(np.load(P('tile_features.npz')).files)
    TR = [i for i in TR if 'F_%d' % i in keys]
print('training maps for the blind estimator:', len(TR), flush=True)
TRT = np.array([tile_labels(i) for i in TR])          # (maps, 400, 10)
TRM = TRT.mean(1)
BLIND_M = np.exp(np.log(TRM+1).mean(0))-1
ARITH_M = TRM.mean(0)
TRT2 = TRT.reshape(-1, NB)
BLIND_T = np.exp(np.log(TRT2+1).mean(0))-1
ARITH_T = TRT2.mean(0)

LT, LM = load('linear_tile_preds'), load('linear_map_preds')
HL, HP = load('head_linear_preds'), load('head_posterior_preds')


def blind_err(y, level='map'):
    b = BLIND_M if level == 'map' else BLIND_T
    return le(np.broadcast_to(b, y.shape), y)


def floor(y):
    return np.log(y+1).std(0)


_ref = HL or LM or HP
if _ref:
    for s in ['held-out', 'ROI']:
        y = _ref[s]['y']; f, be = floor(y), blind_err(y)
        print('%-8s floor %.2f / %.3f   blind %.2f / %.2f   (faintest / brightest bin)'
              % (s, f[0], f[-1], be[0], be[-1]), flush=True)

print('writing figures to', OUT, flush=True)

# ======================================================================== Fig. 2
panels = [('per tile: linear fit', LT, 'tile'),
          ('per map: linear fit', LM, 'map'),
          ('per map: aggregation network', HL, 'map')]
panels = [p for p in panels if p[1] is not None]
if panels:
    fig, axs = plt.subplots(1, len(panels), figsize=(W, 2.55), sharey=True, squeeze=False)
    for ax, (title, D, lev) in zip(axs[0], panels):
        ax.axhspan(1, 10, color='#f6dede', lw=0, zorder=0)
        ax.axhline(1, c='k', lw=0.8)
        for s in SETS:
            y, p = D[s]['y'], D[s]['pred']
            be = blind_err(y, lev)
            ax.plot(XC, le(p, y)/be, marker=SM[s], c=SC[s], ms=4)
            ax.plot(XC, floor(y)/be, ls=':', c=SC[s], lw=1.1)
        ax.set_yscale('log'); ax.set_ylim(0.03, 6); fluxaxis(ax, label=False)
        logaxis(ax, 'y'); ax.yaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1, 3]))
        ax.set_title(title, fontsize=9, pad=4)
    axs[0][0].set_ylabel(r'error ratio $r$ to blind')
    fig.supxlabel(r'flux density $S$ [%s]' % UJY, fontsize=10.5, y=-0.02)
    fig.subplots_adjust(wspace=0.14)
    hs = [set_handle(s) for s in SETS]
    toplegend(fig, [hs[0], Line2D([], [], ls=':', c='k', lw=1.1, label='best constant (knows the test set)'),
                    hs[1], Patch(color='#f6dede', label='worse than blind'), hs[2]], ncol=3, pad=0.09)
    saved(fig, 'fig02_ratio_to_blind')
else:
    skip('Fig. 2', 'no linear_*_preds or head_linear_preds files')

# ======================================================================== Fig. 3
if LT or LM:
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True)
    for ax, (title, D, lev, extra) in zip(axs, [('per tile', LT, 'tile', None), ('per map', LM, 'map', HL)]):
        ax.axhline(0.3, ls='--', c='k', lw=0.7)
        if D is None:
            inlay(ax, title + ': no data'); continue
        y = D['held-out']['y']
        est_line(ax, 'blind', XC, blind_err(y, lev))
        est_line(ax, 'lin', XC, le(D['held-out']['pred'], y))
        if extra is not None:
            est_line(ax, 'net', XC, le(extra['held-out']['pred'], extra['held-out']['y']))
        ax.set_yscale('log'); fluxaxis(ax); logaxis(ax, 'y')
        inlay(ax, title + ', held-out skies', 'll')
        ax.text(EDGES[-1]*0.95, 0.3*1.08, r'30%', ha='right', va='bottom', fontsize=8.5)
    axs[0].set_ylabel(r'log error $\sigma$')
    fig.subplots_adjust(wspace=0.08)
    toplegend(fig, [est_handle(k) for k in ['blind', 'lin', 'net']], ncol=2)
    saved(fig, 'fig03_log_errors_heldout')
else:
    skip('Fig. 3', 'no linear_fit_baseline.py outputs')


# ======================================================================== scatter grids
def bin_grid(nrows=4, ncols=3):
    fig, axs = plt.subplots(nrows, ncols, figsize=(W, W*nrows/ncols*1.02))
    axs = list(axs.flat)
    for ax in axs[NB:]:
        ax.axis('off')
    return fig, axs


def scatter_grid(series, blind, arith, fname, xlab, ylab, key_title=None, ms=9):
    """one panel per flux bin, prediction vs truth. series: [(y, p, color, marker, label, alpha)]"""
    fig, axs = bin_grid()
    for b in range(NB):
        ax = axs[b]
        allv = np.concatenate([np.r_[y[:, b], p[:, b]] for y, p, *_ in series] + [[blind[b]]])
        allv = allv[allv > 0]
        lo, hi = allv.min()/1.25, allv.max()*1.25
        ax.plot([lo, hi], [lo, hi], c='k', lw=0.9, zorder=1)
        ax.axhline(blind[b], ls=':', c=OI['grey'], lw=1.2, zorder=1)
        ax.axhline(arith[b], ls='--', c=OI['grey'], lw=0.9, zorder=1)
        for y, p, c, m, lab, al in series:
            ax.scatter(y[:, b], np.maximum(p[:, b], lo), s=ms, c=c, marker=m, alpha=al, linewidths=0, zorder=2)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        logaxis(ax, 'x', lo, hi, 3); logaxis(ax, 'y', lo, hi, 3)
        ax.set_box_aspect(1); ax.tick_params(labelsize=8.5)
        inlay(ax, brange(b), 'ul', fontsize=8.5, box=True)
    key = axs[NB]
    h = [Line2D([], [], c=c, marker=m, ls='none', ms=5, alpha=min(1, al+0.3), label=lab)
         for _, _, c, m, lab, al in series]
    h += [Line2D([], [], c='k', lw=0.9, label='perfect prediction'),
          Line2D([], [], c=OI['grey'], ls=':', lw=1.2, label='blind (geometric mean)'),
          Line2D([], [], c=OI['grey'], ls='--', lw=0.9, label='arithmetic mean')]
    key.legend(handles=h, loc='center left', bbox_to_anchor=(-0.05, 0.5), fontsize=9,
               title=key_title, title_fontsize=9)
    fig.subplots_adjust(hspace=0.22, wspace=0.32)
    outer_labels(fig, axs, xlab, ylab)
    saved(fig, fname)


if LT:
    D = LT['held-out']
    scatter_grid([(D['y'], D['pred'], OI['orange'], 'o', 'one tile', 0.25)], BLIND_T, ARITH_T,
                 'fig04_pertile_linear_heldout', 'true counts per tile', 'predicted counts per tile',
                 key_title='linear fit per tile,\nheld-out skies', ms=3)
else:
    skip('Fig. 4', 'no linear_tile_preds files')

if LM:
    scatter_grid([(LM['ROI']['y'], LM['ROI']['pred'], SC['ROI'], 's', SN['ROI'], 0.55),
                  (LM['held-out']['y'], LM['held-out']['pred'], SC['held-out'], 'o', SN['held-out'], 0.85)],
                 BLIND_M, ARITH_M, 'fig05_permap_linear', 'true mean counts per tile',
                 'predicted mean counts per tile', key_title='linear fit per map')
else:
    skip('Fig. 5', 'no linear_map_preds files')

# ======================================================================== Fig. 7 (stage 2)
hf = P('aggregation_v3_history.json')
if os.path.exists(hf):
    h = json.load(open(hf))
    ep = np.array([r['epoch'] for r in h]); tr = np.array([r['train'] for r in h])
    va = np.array([r['val'] for r in h])
    k = 3                                          # selection rule of the run: mean of last 3 val
    crit = np.array([va[max(0, i-k+1):i+1].mean() for i in range(len(va))])
    best = int(np.argmin(crit))
    fig, ax = plt.subplots(figsize=(W*0.72, 2.9))
    ax.axvspan(ep[best], ep[-1], color='0.93', lw=0, zorder=0)
    ax.plot(ep, tr, c=OI['blue'], lw=1.1)
    ax.plot(ep, va, c=OI['verm'], lw=1.8)
    ax.axvline(ep[best], c='k', lw=0.8, ls='--')
    ax.set_yscale('log'); logaxis(ax, 'y', min(tr.min(), va.min())/1.1, max(tr.max(), va.max())*1.1, 5)
    ax.set_xlim(0, ep[-1]+1); ax.set_xlabel('epoch'); ax.set_ylabel('loss (MSE of log counts)')
    # curve labels and notes placed where they cover no data, wherever the kept epoch is
    n = len(ep)
    early = best < 0.5*(n-1)                       # kept epoch in the first half: labels on the right
    jt, jv = (int(0.82*(n-1)), int(0.82*(n-1))) if early else (int(0.3*(n-1)), int(0.45*(n-1)))
    ax.text(ep[jt], tr[max(0, jt-3):jt+4].min()/1.12, 'training', color=OI['blue'], fontsize=9.5,
            ha='center', va='top')
    ax.text(ep[jv], va[max(0, jv-3):jv+4].max()*1.1, 'validation', color=OI['verm'], fontsize=9.5,
            ha='center', va='bottom')
    curves = [(ep, tr), (ep, va)]
    xm = (ep[best] + 0.5*(ep[-1]-ep[best]) - ax.get_xlim()[0]) / np.diff(ax.get_xlim())[0]
    ax.text(xm, free_y(ax, curves, xm-0.12, xm+0.12), 'stopping\npatience', transform=ax.transAxes,
            ha='center', va='center', fontsize=8, color='0.35')
    xb = (ep[best] - ax.get_xlim()[0]) / np.diff(ax.get_xlim())[0]
    right = xb < 0.5
    xk = xb + (0.015 if right else -0.015)
    ax.text(xk, free_y(ax, curves, *( (xk, xk+0.25) if right else (xk-0.25, xk) )),
            'kept: epoch %d' % ep[best], transform=ax.transAxes, ha='left' if right else 'right',
            va='center', fontsize=8.5)
    saved(fig, 'fig07_training_stage2')
    print('    stage 2: kept epoch %d (3-epoch mean val %.4f), stopped at %d' % (ep[best], crit[best], ep[-1]))
else:
    skip('Fig. 7', 'no aggregation_v3_history.json')

# ======================================================================== Fig. 7b (both stages)
# Stage 1 and stage 2 as one training curve. Stage 2 starts from the network stage 1 kept
# (its lowest validation loss), so stage 1 is drawn up to that epoch and stage 2 follows
# from there; the epochs stage 1 ran past it (its stopping patience) were discarded and
# are left out. The two stages are not distinguished; a vertical line marks the epoch of
# the network that was kept (same selection rule as Fig. 7).
h1f = P('aggregation_history.json')
if os.path.exists(h1f) and os.path.exists(hf):
    h1 = json.load(open(h1f))
    ep1 = np.array([r['epoch'] for r in h1]); tr1 = np.array([r['train'] for r in h1])
    va1 = np.array([r['val'] for r in h1])
    b1 = int(np.argmin(va1))                       # stage 1 keeps its lowest validation loss
    x1 = ep1[:b1+1]
    x2 = ep + x1[-1] + 1                           # stage 2 continues from there
    T = np.r_[tr1[:b1+1], tr]; V = np.r_[va1[:b1+1], va]; X = np.r_[x1, x2]
    fig, ax = plt.subplots(figsize=(W*0.72, 2.9))
    ax.plot(X, T, c=OI['blue'], lw=1.1)
    ax.plot(X, V, c=OI['verm'], lw=1.8)
    ax.axvline(x2[best], c='k', lw=0.9, ls='--', zorder=1)
    lo, hi = min(T.min(), V.min())/1.15, max(T.max(), V.max())*1.15
    ax.set_yscale('log'); ax.set_ylim(lo, hi); logaxis(ax, 'y')
    yt = [m*10.**e for e in range(-3, 3) for m in (1, 2, 5) if lo <= m*10.**e <= hi]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.set_xlim(0, X[-1]+1); ax.set_xlabel('epoch'); ax.set_ylabel('loss (MSE of log counts)')
    ax.legend(handles=[Line2D([], [], c=OI['blue'], lw=1.1, label='training'),
                       Line2D([], [], c=OI['verm'], lw=1.8, label='validation'),
                       Line2D([], [], c='k', lw=0.9, ls='--', label='kept network')],
              loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.5)
    saved(fig, 'fig07b_training_both_stages')
    print('    stage 1: kept epoch %d of %d (val %.4f); stage 2 from epoch %d, kept %d (val %.4f)'
          % (ep1[b1], ep1[-1], va1[b1], x2[0], x2[best], va[best]))
else:
    skip('Fig. 7b', 'needs aggregation_history.json (stage 1) and aggregation_v3_history.json (stage 2)')

# ======================================================================== Fig. 15 (appendix)
# Stage-2 training of the first 5120 run (live weights, 10 validation maps) next to
# this run (averaged weights, 20 validation maps). RADIO_V1_DIR: folder of the first
# run (default ../aggregation_5120); every aggregation_v3_history*.json there is used,
# oldest first; a later file is a continuation from the best epoch of the one before.
# RADIO_V1_TEXT / RADIO_THIS_TEXT: the panel captions ('\n' for a line break); the defaults
# describe the first 5120 run against the v2 run.
import glob
V1_TEXT = os.environ.get('RADIO_V1_TEXT', 'first run: instantaneous weights,\n10 validation maps, 4 maps per step').replace('\\n', '\n')
THIS_TEXT = os.environ.get('RADIO_THIS_TEXT', 'this run: averaged weights,\n20 validation maps, 8 maps per step').replace('\\n', '\n')
V1 = os.environ.get('RADIO_V1_DIR', os.path.join(os.path.dirname(PKG), 'aggregation_5120'))
v1f = sorted(glob.glob(os.path.join(V1, 'aggregation_v3_history*.json')), key=os.path.getmtime)
if v1f and os.path.exists(hf):
    print('    first run histories:', ', '.join(os.path.basename(f) for f in v1f))
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True)
    segs, off = [], 0
    for f in v1f:
        hh = json.load(open(f))
        e = np.array([r['epoch'] for r in hh]) + off
        segs.append((e, np.array([r['train'] for r in hh]), np.array([r['val'] for r in hh])))
        off = e[int(np.argmin(segs[-1][2]))] + 1
    for n, (e, t, v) in enumerate(segs):
        a = 0.35 if n < len(segs)-1 else 1.0
        axs[0].plot(e, t, c=OI['blue'], lw=1.1, alpha=a)
        axs[0].plot(e, v, c=OI['verm'], lw=1.5, alpha=a)
        if n < len(segs)-1:                      # where the continuation started
            axs[0].axvline(segs[n+1][0][0], c='0.5', lw=0.7, ls=':')
    e, t, v = segs[-1]; b = int(np.argmin(v))
    axs[0].plot(e[b], v[b], 's', mfc='none', mec='k', ms=7, mew=1.1)
    axs[1].plot(ep, tr, c=OI['blue'], lw=1.1); axs[1].plot(ep, va, c=OI['verm'], lw=1.5)
    axs[1].plot(ep[best], va[best], 's', mfc='none', mec='k', ms=7, mew=1.1)
    lo = min(min(x[1].min(), x[2].min()) for x in segs + [(None, tr, va)])/1.15
    hi = max(max(x[1].max(), x[2].max()) for x in segs + [(None, tr, va)])*1.1
    for ax, txt, cv in zip(axs, [V1_TEXT, THIS_TEXT],
                           [[(e, t) for e, t, _ in segs] + [(e, v) for e, _, v in segs],
                            [(ep, tr), (ep, va)]]):
        ax.set_yscale('log'); ax.set_ylim(lo, hi); logaxis(ax, 'y', lo, hi, 5)
        ax.set_xlabel('epoch'); ax.set_xlim(0, None)
        ax.text(0.94, free_y(ax, cv, 0.45, 0.98, halfh=0.1), txt, transform=ax.transAxes, ha='right',
                va='center', fontsize=8.3, zorder=5)
    axs[0].set_ylabel('loss (MSE of log counts)')
    fig.subplots_adjust(wspace=0.06)
    toplegend(fig, [Line2D([], [], c=OI['blue'], lw=1.1, label='training'),
                    Line2D([], [], c=OI['verm'], lw=1.5, label='validation'),
                    Line2D([], [], marker='s', mfc='none', mec='k', ls='none', ms=7, label='kept network')], ncol=3)
    saved(fig, 'fig15_training_first_vs_this_run')
else:
    skip('Fig. 15', 'no first-run histories in %s' % V1)

# ======================================================================== Fig. 8
if HL or LM or HP:
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.6), sharey=True)
    for ax, s in zip(axs, SETS):
        y = (HL or LM or HP)[s]['y']
        ax.axhline(0.3, ls='--', c='k', lw=0.7)
        est_line(ax, 'blind', XC, blind_err(y))
        if LM: est_line(ax, 'lin', XC, le(LM[s]['pred'], LM[s]['y']))
        if HP: est_line(ax, 'post', XC, le(HP[s]['pred'], HP[s]['y']))
        if HL: est_line(ax, 'net', XC, le(HL[s]['pred'], HL[s]['y']))
        ax.set_yscale('log'); fluxaxis(ax, label=False); logaxis(ax, 'y')
        ax.set_title(SN[s], fontsize=9.5, pad=4)
    axs[0].set_ylabel(r'log error $\sigma$')
    axs[-1].text(EDGES[-1]*0.95, 0.3*1.08, '30%', ha='right', va='bottom', fontsize=8.5)
    fig.supxlabel(r'flux density $S$ [%s]' % UJY, fontsize=10.5, y=-0.02)
    fig.subplots_adjust(wspace=0.08)
    toplegend(fig, [est_handle(k) for k in ['blind', 'lin', 'net', 'post'] if
                    {'blind': True, 'lin': LM, 'net': HL, 'post': HP}[k] is not None], ncol=2, pad=0.09)
    saved(fig, 'fig08_log_error_all_estimators')
else:
    skip('Fig. 8', 'no head or baseline predictions')

# ======================================================================== Fig. 9
if HL:
    for s, tag in [('held-out', 'a_heldout'), ('ROI', 'b_ROI')]:
        scatter_grid([(HL[s]['y'], HL[s]['pred'], SC[s], SM[s], 'one sky (map)', 0.8)],
                     BLIND_M, ARITH_M, 'fig09%s_map_by_map' % tag, 'true mean counts per tile',
                     'predicted mean counts per tile',
                     key_title='aggregation network,\n%s' % SN[s], ms=14 if s == 'held-out' else 9)
else:
    skip('Fig. 9', 'no head_linear_preds files')

# ======================================================================== posterior head
if HP:
    # Fig. 10: |Z| vs truth
    fig, axs = bin_grid()
    for b in range(NB):
        ax = axs[b]
        xs = np.concatenate([HP[s]['y'][:, b] for s in ['held-out', 'ROI']] + [[ARITH_M[b], BLIND_M[b]]])
        lo, hi = xs.min()/1.25, xs.max()*1.25
        ax.axhspan(0.3, 10, color='#f6dede', lw=0, zorder=0)
        ax.axvline(BLIND_M[b], ls=':', c=OI['grey'], lw=1.2)
        for s in ['ROI', 'held-out']:
            y, p = HP[s]['y'][:, b], HP[s]['pred'][:, b]
            Z = (p - y)/y
            for sel, m in [(Z > 0, '^'), (Z <= 0, 'v')]:
                ax.scatter(y[sel], np.maximum(np.abs(Z[sel]), 1.1e-3), marker=m, s=14 if s == 'held-out' else 8,
                           c=SC[s], alpha=0.85, linewidths=0)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-3, 3); ax.set_xlim(lo, hi)
        logaxis(ax, 'x', lo, hi, 3); logaxis(ax, 'y')
        ax.yaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1]))
        ax.set_box_aspect(1); ax.tick_params(labelsize=8.5)
        inlay(ax, brange(b), 'll', fontsize=8.5, box=True)
    h = [Line2D([], [], c=SC[s], marker='^', ls='none', ms=5, label=SN[s] + ', over') for s in ['held-out', 'ROI']]
    h += [Line2D([], [], c=SC[s], marker='v', ls='none', ms=5, label=SN[s] + ', under') for s in ['held-out', 'ROI']]
    h += [Patch(color='#f6dede', label=r'error $>30\%$'),
          Line2D([], [], c=OI['grey'], ls=':', lw=1.2, label='blind (geometric mean)')]
    axs[NB].legend(handles=h, loc='center left', bbox_to_anchor=(-0.05, 0.5), fontsize=9,
                   title='posterior head mean', title_fontsize=9)
    fig.subplots_adjust(hspace=0.22, wspace=0.32)
    outer_labels(fig, axs, 'true mean counts per tile', r'relative error $|Z|$')
    saved(fig, 'fig10_relative_error_vs_truth')

    # Fig. 11: coverage
    fig, ax = plt.subplots(figsize=(W*0.62, 2.8))
    band = np.sqrt(0.68*0.32/20)
    ax.axhspan(0.68-band, 0.68+band, color='0.9', lw=0)
    ax.axhline(0.68, ls='--', c='k', lw=0.8)
    for s in SETS:
        yt = np.log(HP[s]['y']+1)
        cov = (np.abs(yt - HP[s]['mean_log']) < HP[s]['sigma_log']).mean(0)
        ax.plot(XC, cov, marker=SM[s], c=SC[s])
    ax.set_ylim(-0.03, 1.03); ax.set_ylabel(r'fraction inside the 68% interval'); fluxaxis(ax)
    ax.legend(handles=[set_handle(s) for s in SETS] +
              [(Patch(color='0.9'), Line2D([], [], ls='--', c='k', lw=0.8))],
              labels=[SN[s] for s in SETS] + ['ideal, with scatter for 20 maps'],
              loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5)
    saved(fig, 'fig11_coverage')

    # Fig. 12: relative residuals and predicted widths
    fig, ax = plt.subplots(figsize=(W*0.8, 2.7))
    for k, s in enumerate(['held-out', 'ROI']):
        y, p = HP[s]['y'], HP[s]['pred']
        m, sg = HP[s]['mean_log'], HP[s]['sigma_log']
        x = XC*(0.93 if k == 0 else 1.075)
        v = (p - y)/y
        mu = v.mean(0); lo, hi = np.percentile(v, [16, 84], axis=0)
        ax.errorbar(x, mu, yerr=[mu-lo, hi-mu], fmt=SM[s], c=SC[s], capsize=2.5, ms=4.5, lw=1.2, zorder=3)
        zlo = ((np.exp(m-sg)-1 - y)/y).mean(0); zhi = ((np.exp(m+sg)-1 - y)/y).mean(0)
        ax.vlines(x*1.035, zlo, zhi, color=SC[s], lw=4.5, alpha=0.35, zorder=2)
    ax.axhline(0, c='k', lw=0.8); fluxaxis(ax)
    ax.set_ylabel(r'relative error $\overline{Z}$'); ax.set_ylim(-1, 1)
    ax.legend(handles=[Line2D([], [], c=SC[s], marker=SM[s], ls='none', label=SN[s]) for s in ['held-out', 'ROI']] +
              [Line2D([], [], c='k', marker='|', ms=9, ls='none', label='observed 16$-$84%'),
               Line2D([], [], c='0.6', lw=4.5, alpha=0.6, label='predicted 68% width')],
              loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    saved(fig, 'fig12_residuals_and_widths')

    # Figs. 13, 14: per-sky count curves
    def sky_panel(ax, s, i):
        D = HP[s]; r = list(D['maps']).index(i)
        y, p, m, sg = D['y'][r], D['pred'][r], D['mean_log'][r], D['sigma_log'][r]
        lo, hi = np.exp(m-sg)-1, np.exp(m+sg)-1
        ax.plot(XC, BLIND_M, ls=':', c=OI['grey'], lw=1.2)
        ax.plot(XC, y, c='k', lw=1.3)
        if HL is not None and i in list(HL[s]['maps']):
            ax.plot(XC*1.06, HL[s]['pred'][list(HL[s]['maps']).index(i)], 'D', mfc='none',
                    mec=OI['verm'], ms=4, mew=1.1)
        ax.errorbar(XC, p, yerr=[p-lo, hi-p], fmt='o', c=OI['blue'], ms=3, elinewidth=1.6, capsize=0)
        ax.set_yscale('log'); fluxaxis(ax, label=False); logaxis(ax, 'y')
        inlay(ax, 'map %d' % i, 'ur', fontsize=8.5)

    sky_handles = [Line2D([], [], c='k', lw=1.3, label='truth'),
                   Line2D([], [], c=OI['blue'], marker='o', ms=3, lw=1.6, label='posterior head: mean, 68%'),
                   Line2D([], [], c=OI['verm'], marker='D', mfc='none', ls='none', ms=4, label='linear head'),
                   Line2D([], [], c=OI['grey'], ls=':', lw=1.2, label='blind')]
    roi = list(HP['ROI']['maps'])
    groups = [[i for i in roi if 300+25*g <= i < 325+25*g] for g in range(4)]
    groups = [g for g in groups if g]
    if groups:
        fig, axs = plt.subplots(2, 2, figsize=(W, 4.6), sharex=True, sharey=True)
        for k, (ax, g) in enumerate(zip(axs.flat, groups)):
            rows = [roi.index(i) for i in g]
            bias = np.log((HP['ROI']['pred'][rows, 0]+1)/(HP['ROI']['y'][rows, 0]+1))
            pick = g[int(np.argsort(bias)[len(bias)//2])]             # median faint-bin bias
            sky_panel(ax, 'ROI', pick)
            inlay(ax, 'count model %d' % (k+1), 'll', fontsize=8.5)
        tv = HP['ROI']['y'][[roi.index(i) for g in groups for i in g]]
        axs[0, 0].set_ylim(tv[tv > 0].min()/4, tv.max()*3)
        fig.subplots_adjust(hspace=0.06, wspace=0.06)
        outer_labels(fig, axs.flat, r'flux density $S$ [%s]' % UJY, 'mean counts per tile', dx=0.07, dy=0.07)
        toplegend(fig, sky_handles, ncol=2)
        saved(fig, 'fig13_ROI_models')

    held = list(HP['held-out']['maps'])
    models = [[a, a+1, 200+a, 201+a] for a in [5, 17, 25, 41, 51]]
    fig, axs = plt.subplots(5, 4, figsize=(W, 8.2), sharex=True, sharey=True)
    for r, mod in enumerate(models):
        for c, i in enumerate(mod):
            ax = axs[r, c]
            if i in held:
                sky_panel(ax, 'held-out', i)
            else:
                inlay(ax, 'map %d: n/a' % i, 'ur', fontsize=8.5)
            ax.tick_params(labelsize=8.5)
        axs[r, 0].set_ylabel('model %d' % (r+1), fontsize=9.5)
    tv = HP['held-out']['y']
    axs[0, 0].set_ylim(tv[tv > 0].min()/4, tv.max()*3)
    fig.subplots_adjust(hspace=0.06, wspace=0.06)
    outer_labels(fig, axs.flat, r'flux density $S$ [%s]' % UJY, 'mean counts per tile', dx=0.1, dy=0.045)
    toplegend(fig, sky_handles, ncol=2)
    saved(fig, 'fig14_heldout_skies')
else:
    skip('Figs. 10-14', 'no head_posterior_preds files (run: python3 run_head.py posterior)')

print('DONE', flush=True)
