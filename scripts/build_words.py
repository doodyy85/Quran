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
from PIL import Image, ImageDraw

ROOT = os.environ.get('ROOT', '.')
OUT = os.environ.get('OUT', '.')
API = ('https://api.quran.com/api/v4/verses/by_page/{p}?words=true&per_page=300&mushaf=2'
       '&word_fields=line_number,page_number,position,char_type_name,text_uthmani')
DEBUG_PAGES = {int(x) for x in os.environ.get('DEBUG_PAGES', '1,2,3,52,100,300,601,602,603,604').split(',') if x}
PAGES = range(int(os.environ.get('FROM', 1)), int(os.environ.get('TO', 604)) + 1)
os.makedirs(os.path.join(OUT, 'words-debug'), exist_ok=True)
os.makedirs(os.path.join(OUT, 'words-cache'), exist_ok=True)
MARKERS = json.load(open(os.path.join(ROOT, 'markers.json'), encoding='utf-8'))
BAD_FILE = os.path.join(ROOT, 'bad_pages.txt')   # أرقام صفحات علّمتها بالعين من التطبيق (مفصولة بفواصل)
BAD_PAGES = set()
if os.path.exists(BAD_FILE):
    BAD_PAGES = {int(x) for x in open(BAD_FILE, encoding='utf-8').read().replace('\n', ',').split(',') if x.strip().isdigit()}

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
    return max(w, 0.45)

def get_page(p):
    f = os.path.join(OUT, 'words-cache', f'{p}.json')
    if os.path.exists(f):
        return json.load(open(f, encoding='utf-8'))
    for k in range(6):
        try:
            r = requests.get(API.format(p=p), timeout=40)
            if r.status_code == 200:
                j = r.json(); json.dump(j, open(f, 'w', encoding='utf-8'), ensure_ascii=False)
                time.sleep(0.15); return j
        except Exception as e:
            print('retry', p, e, file=sys.stderr)
        time.sleep(1.5 * (k + 1))
    raise SystemExit(f'تعذّر تحميل صفحة {p} من api.quran.com')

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
    strip = ink[max(0, base - half):base + half + 1]
    col = strip.sum(axis=0)
    runs = []; st = None
    for x in range(l, r + 1):
        if col[x] == 0:
            if st is None: st = x
        elif st is not None: runs.append((st, x - 1)); st = None
    if st is not None: runs.append((st, r))
    runs = [(a, b) for a, b in runs if a > l and b < r]
    C = []; G = []
    for a, b in runs:
        full = (colfull[a:b + 1] == 0).all()
        C.append(r - (a + b) / 2.0); G.append((b - a + 1) * (1.4 if full else 1.0))
    order = np.argsort(C); C = np.array(C)[order]; G = np.array(G)[order]
    m = len(C)
    mk = 0.62 * pitch; sp = 0.1 * pitch
    lw = np.array([letter_w(t) if k == 'w' else 0 for k, t in tokens]); nm = sum(1 for k, _ in tokens if k == 'e')
    u = max(1.0, (W - nm * mk - (n - 1) * sp) / max(1.0, lw.sum()))
    e = np.array([lw[i] * u if tokens[i][0] == 'w' else mk for i in range(n)])
    if m < n - 1:
        cuts = r - np.cumsum(e)[:-1]
        return _fmt(l, r, cuts, n), 99.0
    P = np.concatenate([[0.0], C, [float(W)]]); Gb = np.concatenate([[0], G, [0]])
    M = len(P); INF = 1e18
    dp = np.full((n + 1, M), INF); bk = np.full((n + 1, M), -1, dtype=int); dp[0, 0] = 0
    w = P[None, :] - P[:, None]
    for i in range(1, n + 1):
        ei = e[i - 1]; kind = tokens[i - 1][0]
        valid = w > 0.15 * ei
        with np.errstate(all='ignore'):
            lr = np.log(np.maximum(w, 1e-6) / ei)
        pen = np.where(lr < 0, (lr ** 2) * 3.0, (lr ** 2) * (0.9 if kind == 'w' else 3.0))
        pen = np.where(valid, pen, INF)
        bonus = -0.12 * np.minimum(Gb, 30)[None, :] * (1 if i < n else 0)
        tot = dp[i - 1][:, None] + pen + bonus
        bk[i] = np.argmin(tot, axis=0); dp[i] = np.min(tot, axis=0)
    if dp[n, M - 1] >= INF / 10:
        cuts = r - np.cumsum(e)[:-1]
        return _fmt(l, r, cuts, n), 99.0
    q = M - 1; sel = []
    for i in range(n, 0, -1):
        pq = bk[i, q]; sel.append(q); q = pq
    sel = sel[::-1]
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

def page_tokens(j, p):
    lines = {}
    for v in j.get('verses', []):
        for w in v.get('words', []):
            if w.get('page_number') not in (None, p): continue
            ln = w.get('line_number')
            if ln is None or w.get('char_type_name') not in ('word', 'end'): continue
            kind = 'e' if w.get('char_type_name') == 'end' else 'w'
            lines.setdefault(ln, []).append((kind, w.get('text_uthmani') or '', v['id'], w['position'] - 1))
    return lines

def main():
    result = {}; rep = []; bad = []
    for p in PAGES:
        j = get_page(p); lines = page_tokens(j, p)
        if not lines: rep.append(f'{p}\tلا كلمات'); continue
        ink, rgb = load_page(p); ih, iw = ink.shape
        M = max(lines); ngrid = M if p <= 2 else 15
        gc = run_cuts(ink, ngrid) if p <= 2 else None
        cuts, pitch = gc if gc else grid_cuts(ink, ngrid)
        mks = MARKERS.get(str(p), [])
        # علامات الأسطر: بالترتيب
        mk_iter = iter(range(len(mks)))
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
                boxes, q = segment_line(band, [(t[0], t[1]) for t in toks], pitch, mk)
                tot += q; res.append((ln, bi, toks, boxes, q))
            if best is None or tot < best[0]: best = (tot, off, res)
        tot, off, res = best
        pad = int(0.04 * pitch); words = []; qs = []
        for ln, bi, toks, boxes, q in res:
            qs.append(q)
            if boxes is None: continue
            y0 = max(0, cuts[bi] - (pad if bi > 0 else 6)); y1 = min(ih, cuts[bi + 1] + (pad if bi < ngrid - 1 else 6))
            for (kind, _, g, pos), (x0, x1) in zip(toks, boxes):
                if kind != 'w': continue
                words.append([g, pos, round(x0 * 1000 / iw), round(y0 * 1000 / ih),
                              max(1, round((x1 - x0) * 1000 / iw)), max(1, round((y1 - y0) * 1000 / ih))])
        mq = float(np.mean(qs)) if qs else 99
        worst = max(qs) if qs else 99
        weak = mq > -0.5 or worst > 0.2 or p in BAD_PAGES
        result[str(p)] = [] if weak else words
        rep.append(f'{p}\tسطور={len(lines)} كلمات={len(words)} جودة={mq:.2f} أسوأ-سطر={worst:.2f} إزاحة={off}' + ('  ← اتشالت (التسميع هنا بالآية)' if weak else ''))
        if weak: bad.append((mq, p))
        if p in DEBUG_PAGES or weak:
            im = rgb.copy(); d = ImageDraw.Draw(im)
            for w in words:
                x, y, ww, hh = w[2] * iw / 1000, w[3] * ih / 1000, w[4] * iw / 1000, w[5] * ih / 1000
                d.rectangle([x, y, x + ww, y + hh], outline=(220, 0, 0), width=3)
            im.thumbnail((900, 1500)); im.save(os.path.join(OUT, 'words-debug', f'page-{p:03d}.jpg'), quality=70)
        if p % 50 == 0: print('page', p, file=sys.stderr)
    with open(os.path.join(OUT, 'words.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, separators=(',', ':'))
    bad.sort(reverse=True)
    rep.append(''); rep.append('أضعف الصفحات (راجعها بالعين): ' + ', '.join(str(p) for _, p in bad[:40]))
    open(os.path.join(OUT, 'words-report.txt'), 'w', encoding='utf-8').write('\n'.join(rep))
    print('تمام ✓', sum(len(v) for v in result.values()), 'كلمة')

if __name__ == '__main__':
    main()
