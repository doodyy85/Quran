#!/usr/bin/env python3
"""
بيبني words.json: موضع كل كلمة على صور صفحات المصحف (1.webp … 604.webp في جذر الريبو).
الخطوات: نص الكلمات وأرقام الأسطر من api.quran.com -> تقسيم كل سطر في الصورة لكلمات بالبصمة الأفقية للحبر.
الناتج:
  words.json        {page: [[ayah_global, word_index(من 0), x, y, w, h], ...]}  (بالألف من عرض/ارتفاع الصورة)
  words-report.txt  جودة كل صفحة
  words-debug/*.jpg صور تجريبية فيها المستطيلات (لمراجعتها بالعين)
"""
import json, os, sys, time, unicodedata
import numpy as np, requests
from PIL import Image, ImageDraw

ROOT = os.environ.get('ROOT', '.')
OUT = os.environ.get('OUT', '.')
API = ('https://api.quran.com/api/v4/verses/by_page/{p}?words=true&per_page=300&mushaf=2'
       '&word_fields=line_number,page_number,position,char_type_name,text_uthmani')
DEBUG_PAGES = {int(x) for x in os.environ.get('DEBUG_PAGES', '1,2,3,52,100,300,604').split(',') if x}
PAGES = range(int(os.environ.get('FROM', 1)), int(os.environ.get('TO', 604)) + 1)
os.makedirs(os.path.join(OUT, 'words-debug'), exist_ok=True)
os.makedirs(os.path.join(OUT, 'words-cache'), exist_ok=True)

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

def load_ink(p):
    im = Image.open(os.path.join(ROOT, f'{p}.webp'))
    if im.mode in ('RGBA', 'LA'):
        bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.alpha_composite(im.convert('RGBA')); im = bg
    g = np.asarray(im.convert('L')).astype(float)
    th = min(otsu(g), 200)
    return g < th, im.size

def grid(ink, n):
    prof = ink.sum(axis=1)
    mx = prof.max()
    ys = np.where(prof > 0.02 * mx)[0]
    top, bot = int(ys[0]), int(ys[-1]) + 1
    pitch = (bot - top) / n
    cuts = [top]
    for i in range(1, n):
        c = int(top + i * pitch); w = max(2, int(pitch * 0.3))
        seg = prof[c - w:c + w]
        cuts.append(c - w + int(np.argmin(seg)))
    cuts.append(bot)
    return cuts, pitch

def segment_line(ink, tokens, pitch):
    n = len(tokens)
    col = ink.sum(axis=0)
    xs = np.where(col > 0)[0]
    if n == 0 or len(xs) == 0: return None, 99.0
    l, r = int(xs[0]), int(xs[-1]); W = r - l + 1
    if n == 1: return [(l, r + 1)], 0.0
    mk = 0.66 * pitch; sp = 0.12 * pitch
    lw = [letter_w(t) if k == 'w' else 0 for k, t in tokens]
    nm = sum(1 for k, _ in tokens if k == 'e')
    u = max(1.0, (W - nm * mk - (n - 1) * sp) / max(1.0, sum(lw)))
    wid = [(lw[i] * u if tokens[i][0] == 'w' else mk) for i in range(n)]
    exp = []; acc = 0
    for i in range(n - 1):
        acc += wid[i] + (sp if i > 0 else sp / 2); exp.append(acc)
    thr = max(1, int(0.06 * ink.shape[0]))
    cand = []; run = None
    for x in range(l, r + 1):
        if col[x] <= thr:
            if run is None: run = x
        elif run is not None: cand.append((run, x - 1)); run = None
    if run is not None: cand.append((run, r))
    C = sorted((r - (a + b) / 2.0, b - a + 1) for a, b in cand if a > l and b < r)
    m = len(C); k = n - 1
    if m < k:
        cuts = [r - e for e in exp]; qual = 99.0
    else:
        INF = 1e18
        cost = lambda i, j: 1.5 * ((C[j][0] - exp[i]) / pitch) ** 2 - 0.22 * min(C[j][1], 30)
        dp = np.full((k, m), INF); bk = np.full((k, m), -1, dtype=int)
        for j in range(m): dp[0, j] = cost(0, j)
        for i in range(1, k):
            for j in range(i, m):
                best = INF; bi = -1
                for q in range(i - 1, j):
                    if C[q][0] < C[j][0] and dp[i - 1, q] < best: best = dp[i - 1, q]; bi = q
                if bi >= 0: dp[i, j] = best + cost(i, j); bk[i, j] = bi
        j = int(np.argmin(dp[k - 1])); qual = float(dp[k - 1, j]) / k
        if qual >= INF / 10:
            cuts = [r - e for e in exp]; qual = 99.0
        else:
            sel = [j]
            for i in range(k - 1, 0, -1):
                j = bk[i, j]; sel.append(j)
            cuts = [r - C[j][0] for j in sel[::-1]]
    edges = [r + 1] + [int(round(c)) for c in cuts] + [l]
    return [(edges[i + 1], edges[i]) for i in range(n)], qual

def page_tokens(j, p):
    lines = {}
    for v in j.get('verses', []):
        for w in v.get('words', []):
            if w.get('page_number') not in (None, p): continue
            ln = w.get('line_number')
            if ln is None: continue
            kind = 'e' if w.get('char_type_name') == 'end' else 'w'
            if w.get('char_type_name') not in ('word', 'end'): continue
            lines.setdefault(ln, []).append((kind, w.get('text_uthmani') or '', v['id'], w['position'] - 1))
    return lines

def main():
    result = {}; rep = []; bad = []
    for p in PAGES:
        j = get_page(p); lines = page_tokens(j, p)
        if not lines: rep.append(f'{p}\tلا كلمات'); continue
        ink, (iw, ih) = load_ink(p)
        M = max(lines)
        ngrid = M if p <= 2 else 15
        cuts, pitch = grid(ink, ngrid)
        best = None
        for off in range(0, max(1, ngrid - M + 1)):
            tot = 0.0; res = []
            for ln, toks in sorted(lines.items()):
                bi = ln - 1 + off
                if bi >= ngrid: tot += 99; continue
                band = ink[cuts[bi]:cuts[bi + 1]]
                boxes, q = segment_line(band, [(t[0], t[1]) for t in toks], pitch)
                tot += q
                res.append((ln, bi, toks, boxes, q))
            if best is None or tot < best[0]: best = (tot, off, res)
        tot, off, res = best
        words = []; qs = []
        for ln, bi, toks, boxes, q in res:
            qs.append(q)
            if boxes is None: continue
            y0, y1 = cuts[bi], cuts[bi + 1]
            for (kind, _, g, pos), (x0, x1) in zip(toks, boxes):
                if kind != 'w': continue
                words.append([g, pos, round(x0 * 1000 / iw), round(y0 * 1000 / ih),
                              max(1, round((x1 - x0) * 1000 / iw)), max(1, round((y1 - y0) * 1000 / ih))])
        result[str(p)] = words
        mq = float(np.mean(qs)) if qs else 99
        rep.append(f'{p}\tسطور={len(lines)} كلمات={len(words)} جودة={mq:.2f} إزاحة={off}')
        if mq > -0.5: bad.append((mq, p))
        if p in DEBUG_PAGES or mq > -0.5:
            im = Image.open(os.path.join(ROOT, f'{p}.webp'))
            if im.mode in ('RGBA', 'LA'):
                bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.alpha_composite(im.convert('RGBA')); im = bg
            im = im.convert('RGB'); d = ImageDraw.Draw(im)
            for w in words:
                x, y, ww, hh = w[2] * iw / 1000, w[3] * ih / 1000, w[4] * iw / 1000, w[5] * ih / 1000
                d.rectangle([x, y + 2, x + ww, y + hh - 2], outline=(220, 0, 0), width=3)
            im.thumbnail((900, 1500)); im.save(os.path.join(OUT, 'words-debug', f'page-{p:03d}.jpg'), quality=70)
        if p % 50 == 0: print('page', p, file=sys.stderr)
    with open(os.path.join(OUT, 'words.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, separators=(',', ':'))
    bad.sort(reverse=True)
    rep.append('')
    rep.append('أضعف الصفحات (راجعها بالعين): ' + ', '.join(str(p) for _, p in bad[:40]))
    open(os.path.join(OUT, 'words-report.txt'), 'w', encoding='utf-8').write('\n'.join(rep))
    print('تمام ✓', sum(len(v) for v in result.values()), 'كلمة')

if __name__ == '__main__':
    main()
