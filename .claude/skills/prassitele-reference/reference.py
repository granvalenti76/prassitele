# Compares the active mesh with the user's reference photo: outlines traced from the photo, a board
# of photo and sculpt at the same scale, a table of differences in mm, guide lines in the viewport.
#
#   python3 reference.py fetch <folder> [port]            photo.jpg from get_reference, and what it says
#   python3 reference.py probe <photo> <x0> <x1> [step] [delta] [any|lighter|darker]   outline of one view, row by row
#   python3 reference.py run <config.json>                board, table, guides
#   python3 reference.py clear [port]                     removes the guides
#
# Needs numpy and Pillow. The config is described in SKILL.md.
import base64, json, os, sys, urllib.request
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def call(port, name, args):
    body = json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': name, 'arguments': args}}).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}/mcp', body, {'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream'})
    try:
        res = json.load(urllib.request.urlopen(req, timeout=120))['result']
    except OSError as e:
        sys.exit(f'No agent server on port {port} ({e}): ask the user to turn on Agent > Agent Server (MCP).')
    texts = [c['text'] for c in res['content'] if c['type'] == 'text']
    images = [c['data'] for c in res['content'] if c['type'] == 'image']
    if res.get('isError'):
        sys.exit(f'{name}: {texts[0] if texts else "error"}')
    return [json.loads(t) for t in texts], images


def gray(path):
    return np.asarray(Image.open(path).convert('L')).astype(float)


def outline(g, x0, x1, rows, delta, subject='any'):
    """Leftmost and rightmost subject pixel of each row: the subject differs from the background by delta.
    subject 'lighter' or 'darker' keeps one side only: skin between dark hair, on a middle-grey background."""
    crop = g[:, x0:x1]
    bg = np.median(g[:8])  # the top rows of the whole picture: a crop may start inside the head
    if subject != 'any':
        crop = bg + np.maximum(0, (crop - bg) * (1 if subject == 'lighter' else -1))
    out = {}
    for y in rows:
        if not 0 <= y < g.shape[0]:
            continue
        m = np.abs(crop[y] - bg) > delta
        m = m[:-2] & m[1:-1] & m[2:]  # three in a row: not noise
        xs = np.where(m)[0]
        if len(xs):
            out[y] = (x0 + int(xs[0]), x0 + int(xs[-1]) + 2)
    return out


def cmd_fetch(folder, port):
    os.makedirs(folder, exist_ok=True)
    texts, images = call(port, 'get_reference', {'size': 1024, 'images': ['photo']})
    path = os.path.join(folder, 'photo.jpg')
    open(path, 'wb').write(base64.b64decode(images[0]))
    print(json.dumps(texts[0]))
    print(f'saved {path}: read it, then find each view with probe')


def cmd_probe(photo, x0, x1, step, delta=12, subject='any'):
    g = gray(photo)
    print(f'image {g.shape[1]} x {g.shape[0]}, background {np.median(g[:8]):.0f}')
    o = outline(g, x0, x1, range(0, g.shape[0], step), delta, subject)
    print('row  left right width')
    for y, (l, r) in o.items():
        print(f'{y:4d} {l:5d} {r:5d} {r - l:5d}')
    if o:
        cx = int(np.median([(l + r) / 2 for l, r in o.values()]))
        print(f'brightness down the column x = {cx} (dips are brow shadow, nostrils, the line of the mouth, under the chin):')
        ys = sorted(o)
        print(' '.join(f'{y}:{g[y, cx]:.0f}' for y in range(ys[0], ys[-1] + 1, max(2, step // 2))))


def cmd_run(path):
    cfg = json.load(open(path))
    base = os.path.dirname(os.path.abspath(path))
    port = cfg.get('port', 48765)
    delta = cfg.get('delta', 12)
    photo_path = os.path.join(base, cfg.get('photo', 'photo.jpg'))
    photo = Image.open(photo_path).convert('RGB')
    g = gray(photo_path)

    (scene,), _ = call(port, 'get_scene', {})
    sub = next(s for s in scene['meshes'] if s['active'])
    lo, hi, size3 = sub['bounds']['min_mm'], sub['bounds']['max_mm'], sub['bounds']['size_mm']
    center = sub['bounds']['center_mm']
    SIZE = 768
    extent = max(size3) * 1.45
    mm = extent / SIZE  # mm per pixel of the renders
    kinds = {v['kind'] + ('' if v['kind'] == 'front' else ':' + v.get('faces', 'left')) for v in cfg['views']}
    obs = {'front': 'front', 'profile:left': 'right', 'profile:right': 'left'}
    names = [obs[k] for k in sorted(kinds)]
    _, images = call(port, 'observe', {'views': names, 'size': SIZE, 'center_mm': center, 'extent_mm': extent})
    renders = {n: Image.open(__import__('io').BytesIO(base64.b64decode(d))).convert('RGB') for n, d in zip(names, images)}
    ypx = lambda y: SIZE / 2 - (y - center[1]) / mm

    W, OY = 560, 64
    board = Image.new('RGB', (W * 2 * len(cfg['views']), SIZE + OY), (24, 24, 24))
    d = ImageDraw.Draw(board)
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 17)
    except OSError:
        font = ImageFont.load_default()
    guides, report = [], []
    targets = {'front': [], 'side': []}

    for i, v in enumerate(cfg['views']):
        x0, x1 = v['x']
        front = v['kind'] == 'front'
        ra, rb = v['anchor_rows']
        ya, yb = v.get('sculpt_y_mm') or cfg.get('sculpt_y_mm') or (hi[1], lo[1])
        k = (ya - yb) / (rb - ra)  # mm per photo pixel
        Y = lambda row: ya - (row - ra) * k
        r0, r1 = v.get('rows', [ra, rb])
        o = outline(g, x0, x1, range(r0, r1 + 1, 2), v.get('delta', delta), v.get('subject', 'any'))
        traced = len(o) >= 5
        if not traced:  # busy or flat background: the board and the levels are still worth having
            o = {}
            report.append(f'{v["kind"]}: no outline could be traced (background too close to the subject); levels only')

        skip = lambda row: any(a <= row <= b for a, b in v.get('skip_rows', []))  # ears, earrings: no target there
        step = max(1, len(o) // 60)
        if front:
            cx = v.get('center_x') or (float(np.median([(l + r) / 2 for l, r in o.values()])) if traced else (x0 + x1) / 2)
            X = lambda x: (x - cx) * k
            half_of = {'both': lambda l, r: (r - l) / 2, 'right': lambda l, r: r - cx, 'left': lambda l, r: cx - l}[v.get('half', 'both')]
            targets['front'] += [{'y_mm': round(Y(y), 1), 'half_width_mm': round(half_of(l, r) * k, 1)} for y, (l, r) in list(o.items())[::step] if not skip(y) and half_of(l, r) > 0]
            pts = [[X(l), Y(y), 0] for y, (l, r) in reversed(o.items())] + [[X(r), Y(y), 0] for y, (l, r) in o.items()]
            px = lambda p: (SIZE / 2 + (p[0] - center[0]) / mm, ypx(p[1]))
            render = renders['front']
            # widths against the sculpt
            rows = list(o)[:: max(1, len(o) // 12)]
            sec = call(port, 'measure_sections', {'axis': 'y', 'at_mm': [round(Y(y), 1) for y in rows]})[0][0] if traced else {'sections': []}
            for s, y in zip(sec['sections'], rows):
                if s.get('empty'):  # a row past the top or bottom of the mesh
                    report.append(f'front   y {s["y_mm"]:+7.1f}  outside the sculpt')
                    continue
                l, r = o[y]
                w_photo, w_sculpt = (r - l) * k, s['x_range_mm'][1] - s['x_range_mm'][0]
                report.append(f'front   y {s["y_mm"]:+7.1f}  width photo {w_photo:6.1f}  sculpt {w_sculpt:6.1f}  sculpt is {w_sculpt - w_photo:+6.1f}')
        else:
            left = v.get('faces', 'left') == 'left'
            sign = -1 if left else 1  # +Z is the way the face looks
            f_of = lambda e: e[0] if left else e[1]
            b_of = lambda e: e[1] if left else e[0]
            back_to = (v['back_rows'] or [0, -1])[1] if 'back_rows' in v else r1  # null: hair hides the back
            if traced:
                arow = min(o, key=lambda y: abs(y - v.get('align_row', (ra + rb) // 2)))
                (sec,), _ = call(port, 'measure_sections', {'axis': 'y', 'at_mm': [round(Y(arow), 1)]})
                if sec['sections'][0].get('empty'):
                    sys.exit(f'align_row {arow} falls at y {Y(arow):+.1f} mm, outside the sculpt: pick a row inside it')
                zb, zf = sec['sections'][0]['z_range_mm']
                if v.get('align') == 'front':  # hair hides the back of the skull
                    xm, zm = f_of(o[arow]), zf
                else:
                    xm, zm = (o[arow][0] + o[arow][1]) / 2, (zb + zf) / 2
            else:
                xm, zm = (x0 + x1) / 2, center[2]
            Z = lambda x: zm + sign * (x - xm) * k
            for y, e in list(o.items())[::step]:
                if skip(y):
                    continue
                row = {'y_mm': round(Y(y), 1), 'front_mm': round(Z(f_of(e)), 1)}
                if y <= back_to:
                    row['back_mm'] = round(Z(b_of(e)), 1)
                targets['side'].append(row)
            fr = [[0, Y(y), Z(f_of(e))] for y, e in o.items()]
            bk = [[0, Y(y), Z(b_of(e))] for y, e in o.items() if y <= back_to]
            pts = fr[::-1] + bk
            px = lambda p: (SIZE / 2 + sign * (p[2] - center[2]) / mm, ypx(p[1]))
            render = renders[obs['profile:' + v.get('faces', 'left')]]
            rows = list(o)[:: max(1, len(o) // 12)]
            sec = call(port, 'measure_sections', {'axis': 'y', 'at_mm': [round(Y(y), 1) for y in rows]})[0][0] if traced else {'sections': []}
            for s, y in zip(sec['sections'], rows):
                if s.get('empty'):
                    report.append(f'profile y {s["y_mm"]:+7.1f}  outside the sculpt')
                    continue
                zb, zf = s['z_range_mm']
                line = f'profile y {s["y_mm"]:+7.1f}  front photo {Z(f_of(o[y])):+6.1f}  sculpt {zf:+6.1f}  sculpt is {zf - Z(f_of(o[y])):+6.1f}'
                if y <= back_to:
                    line += f'   back photo {Z(b_of(o[y])):+6.1f}  sculpt {zb:+6.1f}  sculpt is {zb - Z(b_of(o[y])):+6.1f}'
                report.append(line)

        pts = [[round(c, 1) for c in p] for p in pts]
        if len(pts) >= 2:
            guides.append({'points_mm': pts, 'color': 'red', 'label': 'photo, ' + v['kind']})
        # photo panel, scaled so that the anchors sit on the sculpt's
        s = k / mm
        crop = photo.crop((x0, 0, x1, photo.height)).resize((max(1, round((x1 - x0) * s)), max(1, round(photo.height * s))), Image.LANCZOS)
        panel = Image.new('RGB', (W, SIZE), (40, 40, 40))
        mid = cx if front else xm
        panel.paste(crop, (round(W / 2 - (mid - x0) * s), round(ypx(ya) - ra * s)))
        board.paste(panel, (2 * i * W, OY))
        panel = Image.new('RGB', (W, SIZE), (40, 40, 40))
        shift = W / 2 - (SIZE / 2 if front else px([0, 0, zm])[0])
        panel.paste(render, (round(shift), 0))
        board.paste(panel, ((2 * i + 1) * W, OY))
        for p in pts:
            x, y = px(p)
            x, y = (2 * i + 1) * W + shift + x, OY + y
            d.ellipse((x - 1.6, y - 1.6, x + 1.6, y + 1.6), fill=(255, 70, 60))
        d.text((2 * i * W + 10, 20), f'PHOTO {v["kind"]}', fill=(235, 235, 235), font=font)
        d.text(((2 * i + 1) * W + 10, 20), f'SCULPT {v["kind"]}   red: outline of the photo', fill=(235, 235, 235), font=font)
        for name, row in v.get('levels', {}).items():
            y = Y(row)
            d.line((2 * i * W, OY + ypx(y), (2 * i + 2) * W, OY + ypx(y)), fill=(90, 200, 255), width=1)
            d.text((2 * i * W + 6, OY + ypx(y) - 20), f'{name}  y {y:+.0f} mm', fill=(90, 200, 255), font=font)
            half = (hi[0] - lo[0]) / 2
            line = [[-half, y, 0], [half, y, 0]] if front else [[0, y, hi[2] - 40], [0, y, hi[2] + 15]]
            guides.append({'points_mm': [[round(c, 1) for c in p] for p in line], 'color': 'blue', 'label': name})

    out = os.path.join(base, cfg.get('out', 'board.png'))
    board.save(out)
    print(f'board: {out}')
    print('differences (mm; + = the sculpt is wider, or farther toward +Z):')
    print('\n'.join(report))
    if cfg.get('guides', True):
        texts, _ = call(port, 'set_guides', {'guides': guides})
        print(json.dumps(texts[0]))
    if cfg.get('targets', True) and (targets['front'] or targets['side']):
        texts, _ = call(port, 'set_targets', {k: v for k, v in targets.items() if v})
        print('targets for score and try_variants:', json.dumps(texts[0]))


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['fetch'] and len(a) >= 2:
        cmd_fetch(a[1], int(a[2]) if len(a) > 2 else 48765)
    elif a[:1] == ['probe'] and len(a) >= 4:
        cmd_probe(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 10, int(a[5]) if len(a) > 5 else 12, a[6] if len(a) > 6 else 'any')
    elif a[:1] == ['run'] and len(a) == 2:
        cmd_run(a[1])
    elif a[:1] == ['clear']:
        print(call(int(a[1]) if len(a) > 1 else 48765, 'set_guides', {'guides': []})[0][0])
    else:
        sys.exit(__doc__ or 'usage: reference.py fetch | probe | run | clear (see the top of the file)')
