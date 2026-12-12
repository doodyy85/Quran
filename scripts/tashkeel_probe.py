#!/usr/bin/env python3
"""اختبار سريع (Colab): هل نموذج Tarteel بيطلّع تشكيل؟ وبدقة قد إيه؟
pip install transformers torch librosa soundfile requests
python tashkeel_probe.py [tarteel-ai/whisper-tiny-ar-quran | tarteel-ai/whisper-base-ar-quran]
ملاحظة: القارئ (العفاسي) غالبًا ضمن بيانات تدريب EveryAyah، فالنتيجة هنا متفائلة."""
import re, sys, io, requests, librosa
from transformers import pipeline
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'tarteel-ai/whisper-tiny-ar-quran'
AYAT = [(1,2),(1,3),(2,255),(18,99),(36,1),(55,13),(67,1),(94,5),(112,1),(112,2),(112,3),(112,4),(114,1),(114,2)]
MARKS = re.compile('[\u064B-\u0652\u0670]'); LET = re.compile('[\u0621-\u064A\u0671]')
def norm(t):
    t = re.sub('[\u0640\u06D6-\u06ED]', '', t); t = t.replace('\u0671', '\u0627')
    return re.sub(r'\s+', ' ', t).strip()
def plain(t): return MARKS.sub('', norm(t))
def wer(ref, hyp):
    r, h = ref.split(), hyp.split(); d = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, b in enumerate(h, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a != b))
    return d[-1] / max(1, len(r))
asr = pipeline('automatic-speech-recognition', model=MODEL, generate_kwargs={'language': 'arabic', 'task': 'transcribe'})
tot = {'plain': [], 'full': [], 'marks': []}
for s, a in AYAT:
    ref = requests.get(f'https://api.alquran.cloud/v1/ayah/{s}:{a}/quran-uthmani', timeout=30).json()['data']['text']
    au, sr = librosa.load(io.BytesIO(requests.get(f'https://everyayah.com/data/Alafasy_128kbps/{s:03d}{a:03d}.mp3', timeout=60).content), sr=16000)
    hyp = asr({'raw': au, 'sampling_rate': sr})['text']
    ref, hyp = norm(ref), norm(hyp)
    nl = len(LET.findall(hyp)); nm = len(MARKS.findall(hyp))
    tot['plain'].append(wer(plain(ref), plain(hyp))); tot['full'].append(wer(ref, hyp)); tot['marks'].append(nm / max(1, nl))
    print(f'{s}:{a} | بدون تشكيل {tot["plain"][-1]:.2f} | بالتشكيل {tot["full"][-1]:.2f} | تشكيل/حرف {tot["marks"][-1]:.2f}\n  ref: {ref}\n  hyp: {hyp}')
m = lambda k: sum(tot[k]) / len(tot[k])
print(f'\nالمتوسط: WER بدون تشكيل {m("plain"):.2f} | WER بالتشكيل {m("full"):.2f} | علامات لكل حرف {m("marks"):.2f}')
print('الحكم: لو الفرق بين الاتنين أكبر من ~0.15 أو العلامات لكل حرف أقل من ~0.5 → النموذج مش صالح لمراجعة التشكيل.')
