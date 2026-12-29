"""Assemble the final video from recordings of the running application, result figures and text cards.

make_final_video.py STORYBOARD.json OUT.mp4. Nothing here simulates or edits a flight: a "live" part is what
the browser showed, at the recorded rate times "speed", with a caption bar underneath.
Card and caption text may use {a.b.c} to read a value from results/v5_statistics.json.
"""
import json, re, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[1]; W, H, FPS = 1920, 1080, 30; BAR = 92; NAVY, PALE, SOFT = '#13251F', '#F6F7F5', '#A9C2B7'
font = lambda size, bold=False: ImageFont.truetype('/System/Library/Fonts/Avenir Next.ttc', size, index=0 if bold else 7)
STATS = json.loads(p.read_text()) if (p := ROOT/'results/v5_statistics.json').exists() else {}


def fill(text):
    def value(m):
        v = STATS
        for k in m[1].split('|')[0].split('/'): v = v[int(k)] if isinstance(v, list) else v[k]
        return format(v, m[1].split('|')[1]) if '|' in m[1] else str(v)
    return re.sub(r'\{([^}]+)\}', value, text)


def wrap(d, text, f, width):
    lines, line = [], ''
    for w in text.split():
        if line and d.textlength(line+' '+w, font=f) > width: lines.append(line); line = w
        else: line = (line+' '+w).strip()
    return lines+[line]


def card(part):
    page = Image.new('RGB', (W, H), NAVY); d = ImageDraw.Draw(page); y = part.get('top', 110)
    for line in wrap(d, fill(part['title']), font(64, True), W-240): d.text((120, y), line, font=font(64, True), fill=PALE); y += 82
    y += 26
    if 'image' in part:
        img = Image.open(ROOT/part['image']).convert('RGB'); room = H-y-60-62*len(part.get('lines', [])); k = min((W-300)/img.width, (room-60)/img.height); img = img.resize((int(img.width*k), int(img.height*k)), Image.LANCZOS)
        d.rounded_rectangle((120, y, W-120, y+img.height+50), 14, fill='white'); page.paste(img, ((W-img.width)//2, y+25)); y += img.height+82
    for text in part.get('lines', []):
        for line in wrap(d, fill(text), font(36), W-240): d.text((120, y), line, font=font(36), fill=PALE); y += 50
        y += 14 if 'image' in part else 24
    if y > H-20: raise SystemExit(f"card too full: {part['title']}")
    for _ in range(round(part['seconds']*FPS)): yield page


def live(part):
    folder = Path(part['folder']); t = json.loads((folder/'times.json').read_text())['times']; start, stop = t[0]+part.get('from', 0), t[-1]-part.get('cut_end', 0); speed = part.get('speed', 1); total = (stop-start)/speed; f = font(34, True); g = font(22); shown = None
    for i in range(round(total*FPS)):
        now = start+i/FPS*speed; k = max(0, int(np.searchsorted(t, now, 'right'))-1); rec = now-t[0]; caption = [c for c in part['captions'] if c[0] <= rec]; key = (k, len(caption))
        if key != shown:
            shown = key; page = Image.new('RGB', (W, H), NAVY); img = Image.open(folder/f'{k:05d}.jpg').convert('RGB'); page.paste(img.resize((W, H-BAR)) if img.size != (W, H-BAR) else img, (0, 0)); d = ImageDraw.Draw(page)
            text = fill(caption[-1][1]) if caption else ''; d.text((40, H-BAR//2), text, font=f, fill=PALE, anchor='lm'); note = f"Live application, {speed:g}x speed" if speed != 1 else 'Live application'; d.text((W-40, H-BAR//2), note, font=g, fill=SOFT, anchor='rm')
            if d.textlength(text, font=f) > W-120-d.textlength(note, font=g): raise SystemExit(f'caption too long: {text}')
        yield page


def main(board, out):
    out = Path(out).resolve(); parts = json.loads(Path(board).read_text())
    if out.exists(): raise SystemExit(f'{out} exists; choose a new name')
    tool = Path(tempfile.mkdtemp())/'encode'; subprocess.run(['swiftc', '-O', str(ROOT/'scripts/encode_video.swift'), '-o', str(tool)], check=True); enc = subprocess.Popen([str(tool), str(W), str(H), str(FPS), str(out)], stdin=subprocess.PIPE); n = 0; last = None
    for part in parts:
        begin = n
        for page in (card if part['kind'] == 'card' else live)(part):
            if page is not last: raw = page.convert('RGBA').tobytes('raw', 'BGRA'); last = page
            enc.stdin.write(raw); n += 1
        print(f"{begin/FPS:6.1f}-{n/FPS:6.1f} s", part['kind'], part.get('title', part.get('folder')), flush=True)
    enc.stdin.close(); sys.exit(enc.wait())


if __name__ == '__main__': main(*sys.argv[1:])
