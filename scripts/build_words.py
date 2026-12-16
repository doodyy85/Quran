#!/usr/bin/env python3
"""
بيبني words.json: موضع كل كلمة على صور الصفحات (1.webp … 604.webp في جذر الريبو).
- نص الكلمات وأرقام الأسطر من api.quran.com
- علامات نهاية الآيات من markers.json (مواضعها معروفة بدقة، فبتتثبّت وبتتقسّم الأسطر حواليها)
- باقي الكلمات: فراغات الحبر بين الكلمات + عرض كل كلمة المتوقّع (برمجة ديناميكية)
الناتج: words.json  {page: [[ayah_global, word_index(من 0), x, y, w, h], ...]} بالألف من أبعاد الصورة
        words-report.txt, words-debug/*.jpg
"""
import json, os, sys, time, unicodedata
import numpy as np, requests
from scipy import ndimage
from PIL import Image, ImageDraw

ROOT = os.environ.get('ROOT', '.')
OUT = os.environ.get('OUT', '.')
API = 'https://api.quran.com/api/v4/verses/by_page/{p}?words=true&per_page=300&mushaf={m}'                       # تخطيط الأسطر (أرقام الصفحة والسطر لكل كلمة)
API_TXT = 'https://api.quran.com/api/v4/verses/by_page/{p}?words=true&per_page=300&mushaf={m}&word_fields=text_uthmani'   # النص (لتقدير عرض الكلمات)
DEBUG_PAGES = {int(x) for x in os.environ.get('DEBUG_PAGES', '1,2,3,52,100,300,601,602,603,604').split(',') if x}
PAGES = range(int(os.environ.get('FROM', 1)), int(os.environ.get('TO', 604)) + 1)
os.makedirs(os.path.join(OUT, 'words-debug'), exist_ok=True)
os.makedirs(os.path.join(OUT, 'words-cache'), exist_ok=True)
MARKERS = json.load(open(os.path.join(ROOT, 'markers.json'), encoding='utf-8'))
BAD_FILE = os.path.join(ROOT, 'bad_pages.txt')   # أرقام صفحات علّمتها بالعين من التطبيق (مفصولة بفواصل)
BAD_PAGES = set()
if os.path.exists(BAD_FILE):
    BAD_PAGES = {int(x) for x in open(BAD_FILE, encoding='utf-8').read().replace('\n', ',').split(',') if x.strip().isdigit()}

NONJOIN = set('ادذرزوأإآٱؤء')
def max_inner_gaps(t):
    """أقصى عدد فجوات ممكنة جوه الكلمة نفسها: بعد كل حرف مبيتّصلش بالحرف اللي بعده (ا د ذ ر ز و ء ...) ومش آخر حرف في الكلمة.
    كلمة من غير نص = مفيش قيد."""
    ls = [c for c in t if unicodedata.category(c).startswith('L') and c != '\u0640']
    if not ls: return 99
    return sum(1 for c in ls[:-1] if c in NONJOIN)

def letter_w(t):
    w = 0.0
    for c in t:
        if not unicodedata.category(c).startswith('L') or c == '\u0640':
            continue
        if c in 'اأإآٱ': w += 0.45
        elif c in 'ءؤئ': w += 0.6
        elif c in 'لرزدذو': w += 0.7
        elif c in 'يىةه': w += 0.9
        elif c in 'سشصضمعغكقفخحجچ': w += 1.5
        else: w += 1.0
    return w if w > 0 else 4.0 if not t else 0.45

TILE = os.environ.get('TILE', '0') != '0'   # صندوق الكلمة = اتحاد (الحبر ∪ حدود الكلمة × السطر كله) فمفيش فجوات بين الأغطية ومفيش حبر خفيف يطلع
JOINPEN = float(os.environ.get('JOINPEN', 1.5))
_JP = [0.0]   # القيمة الحالية جوه _core (بتتبدّل في analyze)
VIOL = [0]    # مجموع مخالفات حروف الوصل في آخر segment_line (فجوات زيادة عن اللي حروف الكلمة تسمح بيها)   # عقوبة كل فجوة زيادة عن اللي حروف الكلمة تسمح بيه (٠ = إلغاء)
MUSHAFS = [int(x) for x in os.environ.get('MUSHAFS', '2,1,19').split(',') if x.strip()]   # أولهم الأساسي؛ الباقي بدائل بتتجرّب بس للصفحات المشكوك فيها

def _fetch(url, strict):
    for k in range(6 if strict else 3):
        try:
            r = requests.get(url, timeout=40)
            if r.status_code == 200:
                time.sleep(0.15); return r.json()
            if not strict and r.status_code in (400, 404): return None
        except Exception as e:
            print('retry', url, e, file=sys.stderr)
        time.sleep(1.5 * (k + 1))
    return None

def get_page(p, m=2, strict=True):
    f = os.path.join(OUT, 'words-cache', f'{p}.json' if m == 2 else f'{p}_m{m}.json')
    if os.path.exists(f):
        return json.load(open(f, encoding='utf-8'))
    ja = _fetch(API.format(p=p, m=m), strict)
    jb = _fetch(API_TXT.format(p=p, m=m), False)
    if ja is None and jb is None:
        if strict: raise SystemExit(f'تعذّر تحميل صفحة {p} من api.quran.com')
        return None
    base = ja if ja is not None else jb
    txt = {}
    if jb:
        for v in jb.get('verses', []):
            for w in v.get('words', []):
                if w.get('text_uthmani'): txt[(v['id'], w['position'])] = w['text_uthmani']
    na = nb = miss = 0
    for v in base.get('verses', []):
        for w in v.get('words', []):
            na += 1
            t = txt.get((v['id'], w['position']))
            if t: w['text_uthmani'] = t
            elif w.get('char_type_name') == 'word': miss += 1
    if jb: nb = sum(len(v.get('words', [])) for v in jb.get('verses', []))
    base['_diag'] = {'layout_tokens': na, 'text_tokens': nb, 'no_text': miss, 'layout_ok': ja is not None}
    json.dump(base, open(f, 'w', encoding='utf-8'), ensure_ascii=False)
    return base

def otsu(g):
    h, _ = np.histogram(g, bins=256, range=(0, 256)); h = h.astype(float)
    tot = h.sum(); sb = (np.arange(256) * h).sum(); wb = 0; sm = 0; best = 0; th = 128
    for t in range(256):
        wb += h[t]
        if wb == 0: continue
        wf = tot - wb
        if wf == 0: break
        sm += t * h[t]
        mb = sm / wb; mf = (sb - sm) / wf
        v = wb * wf * (mb - mf) ** 2
        if v > best: best = v; th = t
    return th

def load_page(p):
    im = Image.open(os.path.join(ROOT, f'{p}.webp'))
    if im.mode in ('RGBA', 'LA', 'P'):
        im = im.convert('RGBA')
        bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg
    rgb = im.convert('RGB')
    g = np.asarray(rgb.convert('L')).astype(float)
    return g < min(otsu(g), 200), rgb

# ---------- الأسطر ----------
def extents(ink):
    prof = ink.sum(axis=1)
    ys = np.where(prof >= 3)[0]
    return int(ys[0]), int(ys[-1]) + 1, prof

def grid_cuts(ink, n):
    top, bot, prof = extents(ink)
    pitch = (bot - top) / n
    cuts = [top]
    for i in range(1, n):
        c = int(top + i * pitch); w = max(2, int(pitch * 0.3))
        cuts.append(c - w + int(np.argmin(prof[c - w:c + w])))
    cuts.append(bot)
    return cuts, pitch

def run_cuts(ink, n):
    """للصفحتين ١ و٢ (أسطرهم مش على شبكة منتظمة): نلاقي الأسطر من الفراغات الأفقية،
    ولو طلع عدد أكتر من المطلوب بنلزق أصغر فراغات (زي الفراغات اللي جوه إطار اسم السورة)."""
    top, bot, prof = extents(ink)
    k = 5
    sm = np.convolve(prof, np.ones(k) / k, mode='same')
    mask = sm > 0.03 * sm.max()
    runs = []; st = None
    for y, v in enumerate(mask):
        if v and st is None: st = y
        if (not v or y == len(mask) - 1) and st is not None:
            runs.append([st, y]); st = None
    runs = [r for r in runs if r[1] - r[0] > 6]
    if len(runs) < n: return None
    while len(runs) > n:
        gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
        i = int(np.argmin(gaps))
        runs[i] = [runs[i][0], runs[i + 1][1]]; del runs[i + 1]
    cuts = [top] + [(runs[i][1] + runs[i + 1][0]) // 2 for i in range(n - 1)] + [bot]
    pitch = float(np.median([r[1] - r[0] for r in runs[1:]] or [r[1] - r[0] for r in runs]))
    return cuts, pitch

# ---------- تقسيم سطر لكلمات ----------
def _core(ink, tokens, pitch):
    n = len(tokens)
    colfull = ink.sum(axis=0)
    xs = np.where(colfull > 0)[0]
    if n == 0 or len(xs) == 0: return None, 99.0
    l, r = int(xs[0]), int(xs[-1]); W = r - l + 1
    if n == 1: return [(l, r + 1)], 0.0
    rows = ink[:, l:r + 1].sum(axis=1)
    base = int(np.argmax(rows)); half = max(2, int(0.12 * pitch))
    def gather(col, thr):
        runs = []; st = None
        for x in range(l, r + 1):
            if col[x] <= thr:
                if st is None: st = x
            elif st is not None: runs.append((st, x - 1)); st = None
        if st is not None: runs.append((st, r))
        runs = [(a_, b_) for a_, b_ in runs if a_ > l and b_ < r]
        C_ = []; G_ = []
        for a_, b_ in runs:
            full = (colfull[a_:b_ + 1] == 0).all()
            C_.append(r - (a_ + b_) / 2.0); G_.append((b_ - a_ + 1) * (1.4 if full else 1.0))
        order = np.argsort(C_)
        return np.array(C_)[order], np.array(G_)[order]
    strip = ink[max(0, base - half):base + half + 1]
    tries = [(strip.sum(axis=0), 0), (strip.sum(axis=0), 2), (colfull, 0),
             (strip.sum(axis=0), max(3, int(0.08 * strip.shape[0]))), (colfull, 2)]
    for colx, thr in tries:
        C, G = gather(colx, thr)
        m = len(C)
        if m >= n - 1: break
    mk = 0.62 * pitch; sp = 0.1 * pitch
    lw = np.array([letter_w(t) if k == 'w' else (1.8 if k == 'o' else 0) for k, t in tokens]); nm = sum(1 for k, _ in tokens if k == 'e')
    u = max(1.0, (W - nm * mk - (n - 1) * sp) / max(1.0, lw.sum()))
    e = np.array([lw[i] * u if tokens[i][0] in ('w', 'o') else mk for i in range(n)])
    if m < n - 1:
        cuts = r - np.cumsum(e)[:-1]
        VIOL[0] += 50
        return _fmt(l, r, cuts, n), 99.0
    P = np.concatenate([[0.0], C, [float(W)]]); Gb = np.concatenate([[0], G, [0]])
    M = len(P); INF = 1e18
    mi_ = np.array([max_inner_gaps(t) if k == 'w' else 0 for k, t in tokens])
    # وزن كل فجوة: الفجوات الصغيرة جدًا غالبًا ضوضاء (مش فجوة حقيقية) فوزنها قليل
    gw = np.clip(np.concatenate([[0.0], np.asarray(G, float), [0.0]]) / max(4.0, 0.6 * float(np.median(np.abs(G))) if len(G) else 4.0), 0.0, 1.0)
    cs = np.cumsum(gw)
    inner = np.zeros((M, M))
    ia, ib = np.meshgrid(np.arange(M), np.arange(M), indexing='ij')
    inner = np.where(ib > ia, cs[np.maximum(ib - 1, 0)] - cs[ia], 0.0)        # مجموع أوزان الفجوات اللي بين حدّين
    dp = np.full((n + 1, M), INF); bk = np.full((n + 1, M), -1, dtype=int); dp[0, 0] = 0
    w = P[None, :] - P[:, None]
    for i in range(1, n + 1):
        ei = e[i - 1]; kind = tokens[i - 1][0]
        valid = w > 0.15 * ei
        with np.errstate(all='ignore'):
            lr = np.log(np.maximum(w, 1e-6) / ei)
        pen = np.where(lr < 0, (lr ** 2) * 3.0, (lr ** 2) * (0.9 if kind == 'w' else 3.0))
        pen = pen + _JP[0] * np.maximum(0, inner - mi_[i - 1])
        pen = np.where(valid, pen, INF)
        bonus = -0.12 * np.minimum(Gb, 30)[None, :] * (1 if i < n else 0)
        tot = dp[i - 1][:, None] + pen + bonus
        bk[i] = np.argmin(tot, axis=0); dp[i] = np.min(tot, axis=0)
    if dp[n, M - 1] >= INF / 10:
        cuts = r - np.cumsum(e)[:-1]
        VIOL[0] += 50
        return _fmt(l, r, cuts, n), 99.0
    q = M - 1; sel = []
    for i in range(n, 0, -1):
        pq = bk[i, q]; sel.append(q); q = pq
    sel = sel[::-1]
    pv = 0
    for ii, jj in enumerate(sel):
        VIOL[0] += max(0.0, float(inner[pv, jj]) - int(mi_[ii])); pv = jj
    cuts = np.array([r - P[j] for j in sel[:-1]])
    return _fmt(l, r, cuts, n), float(dp[n, M - 1]) / n

def _fmt(l, r, cuts, n):
    edges = [r + 1] + [int(round(c)) for c in cuts] + [l]
    return [(edges[i + 1], edges[i]) for i in range(n)]

def segment_line(ink, tokens, pitch, mk=None):
    n = len(tokens)
    if n == 0: return None, 99.0
    ends = [i for i, (k, _) in enumerate(tokens) if k == 'e']
    if not mk or len(mk) != len(ends): return _core(ink, tokens, pitch)
    colfull = ink.sum(axis=0); xs = np.where(colfull > 0)[0]
    if len(xs) == 0: return None, 99.0
    l, r = int(xs[0]), int(xs[-1])
    out = [None] * n; quals = []
    for j, i in enumerate(ends):
        x0, x1 = mk[j]; out[i] = (int(x0), int(x1) + 1)
    prev_right = r + 1; start = 0
    for i in ends + [n]:
        xl = out[i][1] if i < n else l
        toks = tokens[start:i]
        if toks:
            xl2 = max(l, min(xl, prev_right - 1)); sub = ink[:, xl2:prev_right]
            if sub.shape[1] > 2 and sub.sum() > 0:
                bx, q = _core(sub, toks, pitch)
                if bx is None: return _core(ink, tokens, pitch)
                for t, (a, b) in zip(range(start, i), bx): out[t] = (a + xl2, b + xl2)
                quals.append(q)
            else:
                return _core(ink, tokens, pitch)
        if i < n: prev_right = out[i][0]
        start = i + 1
    return out, (float(np.mean(quals)) if quals else 0.0)

def comp_boxes(ink, cuts, line_info):
    """line_info: {band_index: (tokens, boxes)} ؛ بيرجّع {(band, token_idx): (x0,y0,x1,y1)}
    كل مكوّن حبر متّصل بيتنسب لسطر (بمركزه الرأسي) ولكلمة؛ ولو المكوّن لازق كلمتين بيتقسّم عند حد الكلمة،
    فمفيش حبر يفضل من غير غطا."""
    lab, nl = ndimage.label(ink, structure=np.ones((3, 3), dtype=int))
    if nl == 0: return {}
    objs = ndimage.find_objects(lab)
    cents = ndimage.center_of_mass(ink, lab, range(1, nl + 1))
    out = {}
    def put(k, x0, y0, x1, y1):
        if k in out:
            o = out[k]; out[k] = (min(o[0], x0), min(o[1], y0), max(o[2], x1), max(o[3], y1))
        else: out[k] = (x0, y0, x1, y1)
    for ci, (sl, (cy, cx)) in enumerate(zip(objs, cents)):
        bi = int(np.searchsorted(cuts, cy, side='right')) - 1
        if bi not in line_info: continue
        toks, boxes = line_info[bi]
        y0, y1 = sl[0].start, sl[0].stop; x0, x1 = sl[1].start, sl[1].stop
        ov = []
        for ti, ((kind, *_), (a_, b_)) in enumerate(zip(toks, boxes)):
            o = min(b_, x1) - max(a_, x0)
            if o > 0: ov.append((ti, kind, max(a_, x0), min(b_, x1), o))
        wov = [t for t in ov if t[1] == 'w' and t[4] >= 3]
        if len(wov) >= 2:                      # لازق كلمتين: نقسّمه عند حدودهم
            sub = (lab[y0:y1, x0:x1] == ci + 1)
            for ti, kind, a_, b_, o in wov:
                ys, xs = np.where(sub[:, a_ - x0:b_ - x0])
                if len(ys) == 0: continue
                put((bi, ti), a_ + int(xs.min()), y0 + int(ys.min()), a_ + int(xs.max()) + 1, y0 + int(ys.max()) + 1)
            continue
        owner = None; best = 1e9
        for ti, ((kind, *_), (a_, b_)) in enumerate(zip(toks, boxes)):
            d = 0 if a_ <= cx < b_ else min(abs(cx - a_), abs(cx - b_))
            if d < best: best = d; owner = ti
        if owner is None or toks[owner][0] != 'w': continue
        put((bi, owner), x0, y0, x1, y1)
    return out

def tight_y(ink, x0, x1, cut0, cut1, pitch):
    """الحدود الرأسية للكلمة من الحبر الفعلي في أعمدتها (مش من حدود السطر كله)"""
    ext = int(0.12 * pitch); H, Wd = ink.shape
    ya = max(0, cut0 - ext); yb = min(H, cut1 + ext)
    xa = max(0, int(x0)); xb = min(Wd, int(x1))
    if xb <= xa or yb <= ya: return cut0, cut1
    rp = ink[ya:yb, xa:xb].sum(axis=1)
    if rp.sum() == 0: return cut0, cut1
    lo = max(0, cut0 - ya); hi = min(len(rp), cut1 - ya)
    base = lo + int(np.argmax(rp[lo:hi])) if hi > lo else int(np.argmax(rp))
    g = max(2, int(0.09 * pitch))
    top = base; gap = 0; y = base
    while y > 0:
        y -= 1
        if rp[y] > 0: top = y; gap = 0
        else:
            gap += 1
            if gap > g: break
    bot = base; gap = 0; y = base
    while y < len(rp) - 1:
        y += 1
        if rp[y] > 0: bot = y; gap = 0
        else:
            gap += 1
            if gap > g: break
    return max(0, ya + top - 2), min(H, ya + bot + 3)

def line_metrics(band, boxes, tokens, pitch):
    """مقاييس موضوعية لجودة تقسيم السطر (بتتكتب في words-lines.csv)"""
    colfull = band.sum(axis=0); xs = np.where(colfull > 0)[0]
    if len(xs) == 0 or boxes is None: return dict(bnd=0, cut_ink=0, min_gap=0, med_gap=0, low=0)
    l, r = int(xs[0]), int(xs[-1])
    rows = band[:, l:r + 1].sum(axis=1); base = int(np.argmax(rows)); half = max(2, int(0.12 * pitch))
    col = band[max(0, base - half):base + half + 1].sum(axis=0)
    runs = []; st = None
    for x in range(l, r + 1):
        if col[x] == 0:
            if st is None: st = x
        elif st is not None: runs.append((st, x - 1)); st = None
    widths = [b - a + 1 for a, b in runs if a > l]
    med = float(np.median(widths)) if widths else 0.0
    bnd = 0; cut_ink = 0; gaps = []; low = 0
    for i in range(len(boxes) - 1):
        if tokens[i][0] != 'w' or tokens[i + 1][0] != 'w': continue
        x = boxes[i][0]; bnd += 1
        if col[max(0, x - 1):x + 2].sum() > 0: cut_ink += 1
        gw = 0
        for a, b in runs:
            if a - 2 <= x <= b + 2: gw = b - a + 1; break
        gaps.append(gw)
        if med and gw < 0.6 * med: low += 1
    return dict(bnd=bnd, cut_ink=cut_ink, min_gap=min(gaps) if gaps else 0, med_gap=med, low=low)

ORDER = []
CNT = [7,286,200,176,120,165,206,75,129,109,123,111,43,52,99,128,111,110,98,135,112,78,118,64,77,227,93,88,69,60,34,30,73,54,45,83,182,88,75,85,54,53,89,59,37,35,38,29,18,45,60,49,62,55,78,96,29,22,24,13,14,11,11,18,12,12,30,52,52,44,28,28,20,56,40,31,50,40,46,42,29,19,36,25,22,17,19,26,30,20,15,21,11,8,8,19,5,8,8,11,11,8,3,9,5,4,7,3,6,3,5,4,5,6]
FIRSTG = set(); _g = 1
for _c in CNT: FIRSTG.add(_g); _g += _c
PAGECSV = [['page', 'lines_with_words', 'words', 'uncovered_ink_pct', 'orphan_text_lines', 'fallback_lines', 'api_line_anomaly']]
CSV = []
def page_tokens(js, p, repair=False):
    """js = [json الصفحة p-1, json الصفحة p, json الصفحة p+1] (أي واحد ممكن يكون None).
    كلمات الصفحة p بتتجمّع من الثلاثة (بشرط word.page_number == p للمجاورين)، لأن api.quran.com ساعات بيحط آية في قايمة صفحة
    وكلماتها بتقول صفحة تانية، فكانت الكلمات دي بتضيع. بنشيل التكرار ونرتّب بترتيب المصحف."""
    ORDER.clear()
    seen = {}; stats = dict(from_neighbors=0, no_line=0)
    for k, j in enumerate(js):
        if not j: continue
        cur = (k == 1)
        for v in j.get('verses', []):
            for w in v.get('words', []):
                pn = w.get('page_number')
                if (pn != p) if not cur else (pn not in (None, p)): continue
                if w.get('char_type_name') not in ('word', 'end'): continue
                key = (v['id'], w['position'])
                if key in seen: continue
                ln = w.get('line_number')
                if ln is None: stats['no_line'] += 1; continue
                if not cur: stats['from_neighbors'] += 1
                kind = 'e' if w.get('char_type_name') == 'end' else 'w'
                seen[key] = (ln, kind, w.get('text_uthmani') or '', v['id'], w['position'] - 1)
    rubs = {}
    for j in js:
        if j:
            for v in j.get('verses', []):
                if v.get('rub_el_hizb_number') is not None: rubs[v['id']] = v['rub_el_hizb_number']
    keys = sorted(seen)
    stats['dropped'] = 0
    if repair and keys:
        import bisect
        lns = [seen[k][0] for k in keys]; tails = []; tidx = []; prev = [-1] * len(lns)
        for i, v in enumerate(lns):          # أطول متتالية غير متناقصة في أرقام الأسطر = الكلمات المتسقة مع ترتيب المصحف
            j = bisect.bisect_right(tails, v)
            if j == len(tails): tails.append(v); tidx.append(i)
            else: tails[j] = v; tidx[j] = i
            prev[i] = tidx[j - 1] if j else -1
        keep = set(); i = tidx[-1] if tidx else -1
        while i >= 0: keep.add(i); i = prev[i]
        stats['dropped'] = len(keys) - len(keep)
        keys = [k for i, k in enumerate(keys) if i in keep]
    lines = {}
    for key in keys:
        ln, kind, txt, vid, pos = seen[key]
        if kind == 'w' and pos == 0 and (vid - 1) in rubs and vid in rubs and rubs[vid] != rubs[vid - 1]:
            lines.setdefault(ln, []).append(('o', '\u06de', vid, -1))      # ۞ بيتحط قبل أول كلمة (ممكن يبقى مش مرسوم؛ analyze بيجرّب بيه وبدونه)
        lines.setdefault(ln, []).append((kind, txt, vid, pos))
        ORDER.append(ln)
    return lines, stats

def next_starts_surah(jn, pn):
    """هل أول كلمة في الصفحة التالية هي أول كلمة في سورة؟ (يعني إطار اسم السورة/البسملة اللي في آخر الصفحة دي تابعين لها)"""
    if not jn: return False
    first = None
    for v in jn.get('verses', []):
        for w in v.get('words', []):
            if w.get('page_number') not in (None, pn) or w.get('char_type_name') != 'word' or w.get('line_number') is None: continue
            k = (w['line_number'], v['id'], w['position'])
            if first is None or k < first: first = k
    return bool(first and first[2] == 1 and first[1] in FIRSTG)

JOIN_FIXED = [0]; LV = {}; ORN_USED = [0]
def analyze(p, js, ink, rgb, mush, merge=True):
    """بيحلّل صفحة واحدة بتخطيط (طبعة) واحد ويرجّع كل النتايج من غير ما يكتب أي ملف.
    بيرجّع None لو الطبعة دي مفيهاش أرقام أسطر."""
    ih, iw = ink.shape
    nxt_surah = next_starts_surah(js[2], p + 1) if len(js) > 2 else False
    lines, pstats = page_tokens(js, p, repair=merge)
    anomaly = pstats['dropped'] > max(6, 0.04 * sum(len(v) for v in lines.values())) or any(ORDER[i] > min(ORDER[i + 1:]) for i in range(len(ORDER) - 1)) if len(ORDER) > 1 else False
    if not lines: return None
    M = max(lines); ngrid = M if p <= 2 else 15
    gc = run_cuts(ink, ngrid) if p <= 2 else None
    cuts, pitch = gc if gc else grid_cuts(ink, ngrid)
    mks = MARKERS.get(str(p), [])
    best = None
    for off in range(0, max(1, ngrid - M + 1)):
        tot = 0.0; res = []; mi = 0
        for ln, toks in sorted(lines.items()):
            bi = ln - 1 + off
            ne = sum(1 for t in toks if t[0] == 'e')
            mk = None
            if ne and mi + ne <= len(mks):
                cand = mks[mi:mi + ne]
                ycs = [(c[2] + c[3]) / 2 * ih / 1000 for c in cand]
                if bi < ngrid and all(cuts[bi] - pitch <= y <= cuts[bi + 1] + pitch for y in ycs):
                    mk = [(c[0] * iw / 1000, c[1] * iw / 1000) for c in cand]
            mi += ne
            if bi >= ngrid: tot += 99; continue
            band = ink[cuts[bi]:cuts[bi + 1]]
            def seg_line(tk):
                _JP[0] = 0.0; VIOL[0] = 0
                boxes_, q_ = segment_line(band, tk, pitch, mk)           # التقسيم القديم بالظبط
                v_ = VIOL[0]
                if JOINPEN > 0 and boxes_ is not None and len(tk) > 1 and v_ > 0.5:
                    _JP[0] = JOINPEN; VIOL[0] = 0
                    b1_, q1_ = segment_line(band, tk, pitch, mk)         # + قيد حروف الوصل
                    v1_ = VIOL[0]; _JP[0] = 0.0
                    if b1_ is not None and v1_ < v_ - 0.5:
                        m0_ = line_metrics(band, boxes_, tk, pitch); m1_ = line_metrics(band, b1_, tk, pitch)
                        if m1_['cut_ink'] <= m0_['cut_ink']:           # ما نقبلش حدود بتقطع حبر أكتر
                            boxes_, q_, v_ = b1_, q1_ - JOINPEN * v1_ / max(1, len(tk)), v1_; JOIN_FIXED[0] += 1
                return boxes_, q_, v_
            toks_nO = [t for t in toks if t[0] != 'o']
            tk = [(t[0], t[1]) for t in toks_nO]
            boxes, q, v_cur = seg_line(tk)                      # من غير ۞
            if len(toks_nO) != len(toks):                        # آية بداية ربع: ممكن يكون في ۞ مرسوم قبل أول كلمة
                tkO = [(t[0], t[1]) for t in toks]
                bO, qO, vO = seg_line(tkO)
                if bO is not None and (boxes is None or qO < q - 0.1 or vO < v_cur - 0.2):   # ۞ موجود فعلًا لو الجديد قلّل مخالفات حروف الوصل أو حسّن الجودة
                    boxes, q, v_cur, toks_nO = bO, qO, vO, toks; ORN_USED[0] += 1
            toks = toks_nO
            LV[(off, ln)] = v_cur
            tot += q; res.append((ln, bi, toks, boxes, q))
        if best is None or tot < best[0]: best = (tot, off, res)
    tot, off, res = best
    words = []; qs = []; csvrows = []; texts = {}
    line_info = {bi: (toks, boxes) for ln, bi, toks, boxes, q in res if boxes is not None}
    CB = comp_boxes(ink, cuts, line_info)
    for ln, bi, toks, boxes, q in res:
        qs.append(q)
        if boxes is None: continue
        met = line_metrics(ink[cuts[bi]:cuts[bi + 1]], boxes, toks, pitch)
        csvrows.append([p, ln, len(toks), round(q, 3), met['bnd'], met['cut_ink'], met['min_gap'], round(met['med_gap'], 1), met['low'], round(LV.get((off, ln), 0), 1)])
        for ti, ((kind, txt, g, pos), (bx0, bx1)) in enumerate(zip(toks, boxes)):
            if kind != 'w': continue
            cb = CB.get((bi, ti))
            if cb:   # صندوق الكلمة = اتحاد كل الحبر اللي ينتمي لها (+ هامش بسيط)
                x0, y0, x1, y1 = cb[0] - 2, cb[1] - 2, cb[2] + 2, cb[3] + 2
                if TILE:   # + بلاطة: حدود الكلمة الأفقية × السطر كله، عشان حتى حافة الحبر الباهتة تتغطّى
                    x0 = min(x0, bx0); x1 = max(x1, bx1); y0 = min(y0, cuts[bi]); y1 = max(y1, cuts[bi + 1])
            else:    # مفيش حبر اتنسب لها: نرجع لحدود السطر
                x0, y0, x1, y1 = bx0, cuts[bi], bx1, cuts[bi + 1]
            x0 = max(0, x0); y0 = max(0, y0); x1 = min(iw, x1); y1 = min(ih, y1)
            words.append([g, pos, round(x0 * 1000 / iw), round(y0 * 1000 / ih),
                          max(1, round((x1 - x0) * 1000 / iw)), max(1, round((y1 - y0) * 1000 / ih))])
            texts[(g, pos)] = txt
    # --- مقاييس الصفحة ---
    cov = np.zeros(ink.shape, bool); tm = np.zeros(ink.shape, bool)
    for ln_, bi_, toks_, boxes_, q_ in res:
        if boxes_ is None: continue
        tm[cuts[bi_]:cuts[bi_ + 1], :] = True
        for (kind_, *_r), (ax, bx) in zip(toks_, boxes_):
            if kind_ in ('e', 'o'): cov[cuts[bi_]:cuts[bi_ + 1], max(0, int(ax)):int(bx)] = True   # علامة رقم الآية و۞ مش بتتغطّى بقصد، فمش بتتحسب حبر مكشوف
    for w in words:
        x0_ = int(w[2] * iw / 1000); y0_ = int(w[3] * ih / 1000)
        cov[y0_:y0_ + int(w[5] * ih / 1000) + 1, x0_:x0_ + int(w[4] * iw / 1000) + 1] = True
    gray = np.asarray(rgb.convert('L')); light = gray < 235
    unc_l = int((light & tm & ~cov).sum()); tot_l = int((light & tm).sum())
    unc_light = 100.0 * unc_l / tot_l if tot_l else 0.0
    tot_ink = int((ink & tm).sum()); unc = int((ink & tm & ~cov).sum())
    unc_pct = 100.0 * unc / tot_ink if tot_ink else 0.0
    # سطور فيها حبر نص بس مفيهاش كلمات من الـAPI (غير اسم السورة والبسملة) = اختلاف ترقيم/تخطيط الصفحة
    hdr = set()
    for ln0, toks0 in lines.items():
        for t0 in toks0:
            if t0[0] == 'w' and t0[3] == 0 and t0[2] in FIRSTG:
                hdr.add(ln0 - 1 + off)
                if t0[2] not in (1, 1236): hdr.add(ln0 - 2 + off)
    masses = [int(ink[cuts[i]:cuts[i + 1]].sum()) for i in range(ngrid)]
    have = {bi_ for ln_, bi_, *_r in res}
    typ = float(np.median([masses[i] for i in have])) if have else 0
    orphans = [i + 1 for i in range(ngrid) if i not in have and (i + 1) not in {h + 1 for h in hdr} and masses[i] > 0.5 * typ and typ > 0
               and (i + 1) not in hdr]
    if nxt_surah and have:   # إطار اسم السورة (+البسملة) اللي في آخر الصفحة وتابع للسورة اللي بتبدأ في الصفحة اللي بعدها: مش سطر ناقص
        last = max(have)
        orphans = [o for o in orphans if not (last + 1 <= o - 1 <= last + 2)]
    return dict(mush=mush, merge=merge, lines=lines, words=words, texts=texts, csv=csvrows, qs=qs, off=off,
                mq=float(np.mean(qs)) if qs else 99, worst=max(qs) if qs else 99,
                nfall=sum(1 for q in qs if q > 5), unc=unc_pct, unc_light=unc_light, orphans=orphans, anomaly=anomaly, pstats=pstats)

def is_doubt(r):
    return r['anomaly'] or r['nfall'] > 0 or r['worst'] > 0.5 or r['unc'] > 0.5 or len(r['orphans']) > 0

def score(r):
    """أصغر = أحسن. الترتيب: شذوذ ترقيم الأسطر ← سطور فيها حبر من غير كلمات ← حبر مكشوف ← أسطر تقسيمها تقريبي ← الجودة"""
    return (int(r['anomaly']), len(r['orphans']), round(r['unc'] / 0.5), r['nfall'], round(r['worst'], 1), r['mq'])

def suspects(result, texts):
    """مراجعة هندسية لكل الكلمات (من غير صور): ضيّقة جدًا / جنب كلمة ضخمة / ارتفاع غريب → words-suspects.csv"""
    out = []
    for p, v in result.items():
        rows = []
        for w in sorted(v, key=lambda w: w[3] + w[5] / 2):
            c = w[3] + w[5] / 2
            if rows and abs(c - rows[-1][0]) < 28: rows[-1][1].append(w)
            else: rows.append([c, [w]])
        for c, r in rows:
            r.sort(key=lambda w: -(w[2] + w[4]))
            ws = sorted(w[4] for w in r); med = ws[len(ws) // 2]
            for k, w in enumerate(r):
                sc = 0; why = []
                if w[4] < 16: sc += 3; why.append('ضيق جدًا')
                elif w[4] < 22 and med > 60: sc += 1.5; why.append('ضيق')
                nb = [r[j][4] for j in (k - 1, k + 1) if 0 <= j < len(r)]
                if w[4] < 26 and nb and max(nb) > 2.6 * max(w[4], 1) and max(nb) > 150: sc += 1.5; why.append('جنب كلمة ضخمة')
                if w[5] < 22 or w[5] > 85: sc += 1; why.append('ارتفاع غريب')
                if sc >= 1.5: out.append([sc, int(p), w[0], w[1], texts.get((w[0], w[1]), ''), '+'.join(why)])
    out.sort(key=lambda x: (-x[0], x[1]))
    return out

def main():
    result = {}; rep = []; bad = []; TEXTS = {}; CHOSEN = {}
    CSV.append(['page', 'line', 'tokens', 'q', 'boundaries', 'cut_through_ink', 'min_gap_px', 'median_gap_px', 'suspicious_small_gaps', 'join_viol'])
    PAGECSV[0].append('mushaf'); PAGECSV[0].append('uncovered_light_pct')
    for p in PAGES:
        ink, rgb = load_page(p); ih, iw = ink.shape
        best = None; tried = []
        cands = [(MUSHAFS[0], True), (MUSHAFS[0], False)] + [(m, True) for m in MUSHAFS[1:]]
        for k, (m, merge) in enumerate(cands):
            j = get_page(p, m, strict=(m == MUSHAFS[0]))
            tag = f'{m}{"+جيران" if merge else ""}'
            if j is None: tried.append(f'{tag}:مش اتحمّلت'); continue
            jp = get_page(p - 1, m, strict=False) if (merge and p > 1) else None
            jn = get_page(p + 1, m, strict=False) if p < 604 else None   # الصفحة اللي بعدها لازمة دايمًا (كشف إطار السورة)
            if not merge: jn = None
            r = analyze(p, [jp, j, jn if merge else None], ink, rgb, m, merge=merge)
            if r is None:
                tried.append(f'{tag}:بلا أرقام أسطر')
                if k == 0: break
                continue
            dg = (j or {}).get('_diag') or {}
            tried.append(f'{tag}:تخطيط/نص={dg.get("layout_tokens","?")}/{dg.get("text_tokens","?")} بلا-نص={dg.get("no_text","?")} سطور-بلا-كلمات={r["orphans"]} حبر-مكشوف={r["unc"]:.1f}% كلمات={len(r["words"])} من-الجيران={r["pstats"]["from_neighbors"]} متشالة={r["pstats"]["dropped"]} شذوذ={int(r["anomaly"])}')
            r['score'] = score(r)
            if best is None or r['score'] < best['score']: best = r
            if k == 0 and not is_doubt(r): break      # الأول سليم: مفيش داعي نجرّب غيره
        if best is None: rep.append(f'{p}\tلا كلمات'); continue
        r = best; words = r['words']; CSV.extend(r['csv']); TEXTS.update(r['texts'])
        weak = r['anomaly'] or p in BAD_PAGES
        doubt = (not weak) and is_doubt(r)
        CHOSEN[p] = r['mush']
        result[str(p)] = [] if weak else words
        PAGECSV.append([p, len(r['lines']), len(words), round(r['unc'], 3), ';'.join(map(str, r['orphans'])), r['nfall'], int(r['anomaly']), r['mush'], round(r['unc_light'], 3)])
        alt = '' if r['mush'] == MUSHAFS[0] else f'  [اتغيّرت الطبعة إلى {r["mush"]}]'
        rep.append(f'{p}\tسطور={len(r["lines"])} كلمات={len(words)} جودة={r["mq"]:.2f} أسوأ-سطر={r["worst"]:.2f} تغطية={100-r["unc"]:.2f}% إزاحة={r["off"]} طبعة={r["mush"]}'
                   + ('  ← اتشالت (التسميع هنا بالآية)' + (' [أرقام أسطر API غير منتظمة]' if r['anomaly'] else '') if weak else
                      (f'  ?؟ مشكوك فيها (سطور تقسيمها تقريبي: {r["nfall"]}، حبر مكشوف: {r["unc"]:.2f}%، سطور بلا كلمات: {r["orphans"]})' if doubt else ''))
                   + (f'  [كلمات اتجابت من الصفحات المجاورة: {r["pstats"]["from_neighbors"]}]' if r['pstats']['from_neighbors'] else '')
                   + (f'  [كلمات بلا رقم سطر في الـAPI: {r["pstats"]["no_line"]}]' if r['pstats']['no_line'] else '')
                   + (f'  [كلمات اتشالت لأن ترتيب سطرها غلط: {r["pstats"]["dropped"]}]' if r['pstats']['dropped'] else '')
                   + ('' if r['merge'] else '  [من غير دمج الجيران]')
                   + alt + (('  | جرّبنا: ' + ' ؛ '.join(tried)) if len(tried) > 1 else ''))
        if weak or doubt: bad.append((r['mq'], p))
        if p in DEBUG_PAGES or weak or doubt:
            im = rgb.copy(); d = ImageDraw.Draw(im)
            for w in words:
                x, y, ww, hh = w[2] * iw / 1000, w[3] * ih / 1000, w[4] * iw / 1000, w[5] * ih / 1000
                d.rectangle([x, y, x + ww, y + hh], outline=(220, 0, 0), width=3)
            im.thumbnail((900, 1500)); im.save(os.path.join(OUT, 'words-debug', f'page-{p:03d}.jpg'), quality=70)
        if p % 50 == 0: print('page', p, file=sys.stderr)
    import csv
    with open(os.path.join(OUT, 'words-lines.csv'), 'w', encoding='utf-8', newline='') as f:
        csv.writer(f).writerows(CSV)
    with open(os.path.join(OUT, 'words-pages.csv'), 'w', encoding='utf-8', newline='') as f:
        csv.writer(f).writerows(PAGECSV)
    sus = suspects(result, TEXTS)
    with open(os.path.join(OUT, 'words-suspects.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w_ = csv.writer(f); w_.writerow(['score', 'page', 'ayah_global', 'word_idx', 'text', 'why']); w_.writerows(sus)
    with open(os.path.join(OUT, 'words.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, separators=(',', ':'))
    bad.sort(reverse=True)
    sw = sum(1 for m in CHOSEN.values() if m != MUSHAFS[0])
    rep.append(''); rep.append(f'صفحات اتغيّرت طبعتها تلقائيًا: {sw}' + (' → ' + ', '.join(f'{p}:{m}' for p, m in CHOSEN.items() if m != MUSHAFS[0]) if sw else ''))
    rep.append(f'أسطر اتحسّن تقسيمها بقيد حروف الوصل (مخالفات حروف الوصل قلّت): {JOIN_FIXED[0]}')
    _ul = [float(x[-1]) for x in PAGECSV[1:]]
    rep.append(f'حبر خفيف (حافة باهتة) مكشوف بعد التغطية: متوسط {sum(_ul)/max(1,len(_ul)):.3f}% | أقصى {max(_ul) if _ul else 0:.3f}%')
    rep.append(f'أسطر اتعرّف فيها ۞ (علامة ربع الحزب) قبل أول كلمة: {ORN_USED[0]}')
    rep.append(f'كلمات مشبوهة هندسيًا (words-suspects.csv): {len(sus)}')
    rep.append('أضعف الصفحات (راجعها بالعين): ' + ', '.join(str(p) for _, p in bad[:40]))
    open(os.path.join(OUT, 'words-report.txt'), 'w', encoding='utf-8').write('\n'.join(rep))
    print('تمام ✓', sum(len(v) for v in result.values()), 'كلمة')

if __name__ == '__main__':
    main()
