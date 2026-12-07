# Level lines of a head: finds the landmarks of the profile on the midline of the face (brow,
# root and tip of the nose, nose base, mouth, chin, top) and draws the midline and a line around
# the face at each level as guides, lying on the surface.
#
#   python3 levels.py measure [port] [--mesh ID] [--json]
#   python3 levels.py draw [port] [--mesh ID] [--levels brow,nose_base,mouth,chin] [--wrap DEG] [--no-midline]
#   python3 levels.py clear [port]
#
# With --photo "brow=418,nose_base=615,mouth=690,chin=850" (heights of the levels in the reference
# photo, in its pixels, downward) both commands compare: one scale from two anchors (--anchors,
# default top,chin, or brow,chin when the photo has no top), the height each level should have on
# the sculpt, the difference in mm. draw adds, where it is over --tol mm (default 2), a blue line at
# the height from the photo and an arrow from the sculpt's level to it, and marks the same levels on the
# photo itself (set_reference_marks), in the same colors, from --photo-face L,R (the face's left and
# right edge in the photo, default the middle half of its width). The pixels are those of the copy
# reference.py fetch saves (longest side 1024); --photo-image W,H for another copy.
#
# With --canon loomis it draws an ideal head instead, the main use: top to chin divided as in
# CANONS, a yellow line at each ideal level with a dot on the midline, the top and the chin as
# anchors. On a sphere or an egg the chin is the bottom of the mesh; --chin Y sets it. --with-levels
# adds the levels found on the sculpt, green when within --tol of their ideal line. With --photo too, the photo gets the same ideal lines (from its top and chin, or
# from its brow and chin when hair hides the top: then on the sculpt too), and the table says how far
# each level is from the ideal on the photo and on the sculpt, in units: compare the two.
#
# Default port 48765, default mesh the active one. Only the mesh measured is seen: other meshes
# (eyes, a reference) neither hide it nor get measured. Needs depth_map on the server.
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference import call

LEVELS = ['brow', 'nose_base', 'mouth', 'chin']

# Ideal heads: where each level falls from the top, in units, and how many units the head is from top
# to chin. Loomis: the face from the hairline to the chin in three equal parts (hairline-brow,
# brow-nose base, nose base-chin), about half a part from the top of the head to the hairline, the
# eyes halfway from top to chin, the line between the lips a third of the way from nose base to chin.
CANONS = {
    'loomis': {'units': 3.5, 'levels': {'hairline': 0.5, 'brow': 1.5, 'eyes': 1.75, 'nose_base': 2.5, 'mouth': 2.5 + 1 / 3, 'chin': 3.5}},
}
NAMES = ['top', 'brow', 'nasion', 'nose_tip', 'nose_base', 'mouth', 'chin_front', 'chin']


def dmap(port, mesh, view, lo, hi, step, facing=-1):
    t, _ = call(port, 'depth_map', {'view': view, 'min_mm': lo, 'max_mm': hi, 'step_mm': step, 'min_facing': facing, 'meshes': [mesh]})
    return t[0]


def column(port, mesh, x, b, view='front', step=1.0):
    """Hits of one column of rays at x (front: top to bottom; top/bottom: front to back)."""
    lo, hi = b['min_mm'], b['max_mm']
    d = dmap(port, mesh, view, [x - 0.25, lo[1] - 1, lo[2] - 1], [x + 0.25, hi[1] + 1, hi[2] + 1], step)
    c = d['cols']
    return [p for p in d['points'][::c] if p]


def smooth(v, k=1):
    return [sum(v[max(0, i - k):i + k + 1]) / len(v[max(0, i - k):i + k + 1]) for i in range(len(v))]


def face_midline(port, mesh, b, x, y0, y1):
    """x of the plane the face is most symmetric about, between heights y0 and y1."""
    d = dmap(port, mesh, 'front', [x - 50, y0, b['min_mm'][2] - 1], [x + 50, y1, b['max_mm'][2] + 1], 1, 0.2)
    rows = [d['points'][r * d['cols']:(r + 1) * d['cols']] for r in range(d['rows'])]
    best = None
    for k in range(-40, 41):  # x0 = x + k/4
        x0, err, n = x + k / 4, 0.0, 0
        for row in rows:
            z = {round(p[0] * 4): p[2] for p in row if p}
            for p in row:
                if p and p[0] > x0 + 3:
                    q = z.get(round((2 * x0 - p[0]) * 4))
                    if q is not None:
                        err += abs(p[2] - q); n += 1
        if n > 200 and (best is None or err / n < best[1]):
            best = (x0, err / n)
    return best[0] if best else x


def landmarks(port, mesh):
    scene, _ = call(port, 'get_scene', {})
    scene = scene[0]
    mesh = mesh or scene['active_mesh']
    b = next(m['bounds'] for m in scene['meshes'] if m['id'] == mesh)
    top = b['max_mm'][1]
    x0 = b['center_mm'][0]
    for _ in range(2):
        prof = column(port, mesh, x0, b)
        # Nose tip: the most forward point between 70 and 170 mm below the top.
        band = [p for p in prof if top - 170 < p[1] < top - 70]
        tip = max(band, key=lambda p: p[2])
        x1 = face_midline(port, mesh, b, x0, tip[1] - 60, tip[1] + 35)
        if abs(x1 - x0) < 0.3:
            break
        x0 = x1
    ys = [p[1] for p in prof]
    zs = smooth([p[2] for p in prof])
    th = smooth([math.degrees(math.atan2(p[4], p[5])) for p in prof])  # 0 forward, -90 down, +90 up
    it = min(range(len(prof)), key=lambda i: abs(ys[i] - tip[1]))
    out = {'mesh': mesh, 'midline_x': round(x0, 1), 'top': {'y': top}}
    notes = []
    # A nose stands out of the line joining the profile 25 mm above and below it (a sphere: 3 mm).
    ia = min(range(len(prof)), key=lambda i: abs(ys[i] - ys[it] - 25))
    ib = min(range(len(prof)), key=lambda i: abs(ys[i] - ys[it] + 25))
    if zs[it] - (zs[ia] + zs[ib]) / 2 < 6:
        notes.append('no face: nothing stands out of the profile as a nose')
        return out, notes, b
    out['nose_tip'] = {'y': ys[it], 'z': round(zs[it], 1)}

    # Chin: going down from 30 mm under the tip, either the rays leave the chin for the neck (a jump
    # back in z: the underside of the chin is hidden), or the surface turns to face down.
    i30 = next((i for i in range(it, len(prof)) if ys[i] < ys[it] - 30), None)
    ic = next((i for i in range(i30, len(prof) - 1) if zs[i] - prof[i + 1][2] > 12 or th[i] < -60), None) if i30 else None
    if ic is None:
        notes.append('no chin found: under the mouth the profile neither jumps back to the neck nor turns down')
        return out, notes, b
    jump = lambda i: i + 1 < len(prof) and zs[i] - prof[i + 1][2] > 12
    if not jump(ic):
        # The underside is seen from the front: the chin's lowest point is where it faces most down.
        while ic + 1 < len(prof) and th[ic + 1] <= th[ic] and not jump(ic):
            ic += 1
        # A jump just below: the rest of the underside is hidden after all.
        ic = next((i for i in range(ic, min(ic + 5, len(prof))) if jump(i)), ic)
    if not jump(ic):
        chin_y = ys[ic]
    else:
        # The underside is hidden behind the chin: look at it from below.
        under = [p for p in column(port, mesh, x0, b, 'bottom') if prof[ic][2] - 25 < p[2] <= prof[ic][2] + 1 and ys[ic] - 20 < p[1] < ys[ic] + 3]
        chin_y = min([p[1] for p in under] + [ys[ic]])
    out['chin'] = {'y': round(chin_y, 1), 'z': round(prof[ic][2], 1)}
    ipg = max(range(max(it, ic - 20), ic + 1), key=lambda i: zs[i])
    out['chin_front'] = {'y': ys[ipg], 'z': round(zs[ipg], 1)}

    # Nose base: below the tip the surface turns down, then forward again onto the lip, often in two
    # steps (the underside of the nose, a fillet, the lip). The base is where it has made half of
    # that turn back: the fastest turn would jump from one step to the other for a small change.
    im = min(range(it, min(it + 30, ipg)), key=lambda i: th[i])
    if th[im] < -25:
        lip = min(15, max(th[im:min(im + 12, ipg)]))
        half = (th[im] + lip) / 2
        isn = next(i for i in range(im, min(im + 12, ipg)) if th[i] >= half)
        f = (half - th[isn - 1]) / (th[isn] - th[isn - 1]) if isn > im else 1
        y = ys[isn - 1] + f * (ys[isn] - ys[isn - 1]) if isn > im else ys[isn]
        z = zs[isn - 1] + f * (zs[isn] - zs[isn - 1]) if isn > im else zs[isn]
        out['nose_base'] = {'y': round(y, 1), 'z': round(z, 1)}
    else:
        isn = None
        notes.append('no nose base: under the tip the profile never faces down')

    # Mouth: between the nose base (or the tip) and the front of the chin, the bumps of the lips.
    a = (isn or it) + 3
    lo = ipg - 6
    peaks = [i for i in range(a + 1, lo) if zs[i] >= zs[i - 1] and zs[i] > zs[i + 1] and zs[i] - min(zs[a:lo + 1]) > 0.5]
    if len(peaks) >= 2:
        i = min(range(peaks[0], peaks[1] + 1), key=lambda i: zs[i])
        out['mouth'] = {'y': ys[i], 'z': round(zs[i], 1)}
    elif len(peaks) == 1:
        out['mouth'] = {'y': ys[peaks[0]], 'z': round(zs[peaks[0]], 1), 'approx': True}
        notes.append('mouth: one lip mass and no line between the lips; its most forward point is taken')
    else:
        notes.append('no mouth: no lip in the profile')

    # Brow: above the tip, the hollow at the root of the nose, then the most forward point above it.
    # Going up from the tip, the first hollow with a bump at most 30 mm above it that stands out
    # by more than 0.7 mm (the forehead itself slopes back, so the lowest point is no use).
    for ina in range(it - 8, max(1, it - 60), -1):
        if zs[ina] <= zs[ina - 1] and zs[ina] <= zs[ina + 1]:
            ig = max(range(max(0, ina - 30), ina), key=lambda i: zs[i])
            if zs[ig] - zs[ina] > 0.7:
                out['nasion'] = {'y': ys[ina], 'z': round(zs[ina], 1)}
                out['brow'] = {'y': ys[ig], 'z': round(zs[ig], 1)}
                break
    if 'brow' not in out:
        notes.append('no brow: the forehead runs into the nose without a hollow at its root')
    h = top - out['chin']['y']
    out['top_to_chin'] = round(h, 1)
    for k in NAMES:
        if k in out:
            out[k]['frac'] = round((top - out[k]['y']) / h, 3)
    return out, notes, b


def around(port, mesh, b, x0, y, wrap):
    """The line around the face at height y, from the midline to each side, on the surface."""
    lo, hi = b['min_mm'], b['max_mm']
    zc = (lo[2] + hi[2]) / 2
    front = dmap(port, mesh, 'front', [lo[0] - 1, y - 0.5, lo[2] - 1], [hi[0] + 1, y + 0.5, hi[2] + 1], 2, 0.05)['points']
    sides = []
    for side, view in ((1, 'right'), (-1, 'left')):
        pts = [p for p in front if p and (p[0] - x0) * side >= 0]
        pts.sort(key=lambda p: (p[0] - x0) * side)
        s = [p for p in dmap(port, mesh, view, [lo[0] - 1, y - 0.5, lo[2] - 1], [hi[0] + 1, y + 0.5, hi[2] + 1], 2, 0.05)['points'] if p]
        s.sort(key=lambda p: -p[2])
        angle = lambda p: math.degrees(math.atan2((p[0] - x0) * side, p[2] - zc))
        line = []

        def walk(points, ax):
            # ax: the axis the rays were spread along (x from the front, z from the side).
            for p in points:
                if angle(p) > wrap:
                    return
                if line:
                    if angle(p) <= angle(line[-1]):
                        continue
                    # Two neighbouring rays far apart in depth met the two ends of a wall the view
                    # grazes (the side of the nose): the section runs along that wall, so join them.
                    # Anything else far away is a break (an ear, a gap): stop.
                    wall = abs(p[ax] - line[-1][ax]) <= 4.5
                    if math.dist(p[:3], line[-1][:3]) > 7 and not wall:
                        return
                line.append(p)

        walk(pts, 0)
        # The side view carries on where the front one stops seeing the surface.
        walk(s, 2)
        if line:
            sides.append([[x0, y, line[0][2]]] + [[round(c, 1) for c in p[:3]] for p in line])
    return sides


def mark_photo(port, ph, off, opt, ideal=None):
    """The levels of the photo drawn on the photo, in the colors of the guides on the sculpt."""
    t, _ = call(port, 'get_reference', {'size': 256, 'images': ['photo']})
    pw, phh = t[0]['photo_px']
    if isinstance(opt.get('photo-image'), str):
        iw, ih = (float(v) for v in opt['photo-image'].split(','))
    else:
        f = min(1, 1024 / max(pw, phh))
        iw, ih = round(pw * f), round(phh * f)
    if isinstance(opt.get('photo-face'), str):
        left, right = (float(v) for v in opt['photo-face'].split(','))
    else:
        left, right = iw * 0.25, iw * 0.75
    mid = float(opt['photo-mid']) if isinstance(opt.get('photo-mid'), str) else (left + right) / 2
    marks = [{'points_px': [[mid, min(ph.values())], [mid, max(ph.values())]], 'color': 'orange'}]
    for k, y in ph.items():
        o = off.get(k)
        # Against an ideal head the photo's levels are just what they are: orange.
        color = 'orange' if ideal else 'blue' if o and o['far'] else 'green' if o else 'orange'
        marks.append({'points_px': [[left, y], [right, y]], 'color': color, 'label': k.replace('_', ' ')})
        marks.append({'points_px': [[mid, y]], 'color': color})
    for k, y in (ideal or {}).items():
        if k != 'chin':
            # Labelled at the right end, away from the photo's own labels on the left.
            marks.append({'points_px': [[right, y], [left, y]], 'color': 'yellow', 'label': k.replace('_', ' ') + ' (ideal)'})
    r, _ = call(port, 'set_reference_marks', {'marks': marks, 'image_px': [iw, ih]})
    print('photo:', r[0]['note'])


def canon(lm, opt, ph):
    """Levels of an ideal head on the sculpt (and on the photo); prints the table."""
    c = CANONS.get(opt['canon'])
    if not c:
        sys.exit(f"--canon: one of {', '.join(CANONS)}")
    lv = c['levels']
    a1 = 'top' if not ph or 'top' in ph else 'brow'
    if a1 not in lm or 'chin' not in lm:
        sys.exit(f'the ideal head needs {a1} and chin, found on the sculpt')
    f1 = 0 if a1 == 'top' else lv['brow']
    u = (lm[a1]['y'] - lm['chin']['y']) / (c['units'] - f1)
    top = lm[a1]['y'] + f1 * u
    tol = float(opt.get('tol', 2))
    print(f"ideal head ({opt['canon']}), from {a1} and chin: 1 unit = {u:.1f} mm on the sculpt" + ('' if a1 == 'top' else ', top of the head from the brow (hair on the photo)'))
    pu = None
    if ph:
        if 'chin' not in ph or a1 not in ph:
            sys.exit(f'--photo needs {a1} and chin for the ideal head')
        pu = (ph['chin'] - ph[a1]) / (c['units'] - f1)
        ptop = ph[a1] - f1 * pu
    out, ideal = {}, {}
    measured = opt.get('with-levels') or ph
    for k, f in lv.items():
        t = top - f * u
        ideal[k] = round(t, 1)
        line = f"  {k:<11} ideal y {t:7.1f}"
        if measured and k in lm and k not in (a1, 'chin'):
            d = lm[k]['y'] - t
            out[k] = {'target': round(t, 1), 'diff': round(d, 1), 'far': abs(d) > tol}
            line += f"   sculpt {lm[k]['y']:7.1f}  {d / u:+.2f} unit ({d:+.1f} mm)"
        if pu and k in ph and k not in (a1, 'chin'):
            pd = -(ph[k] - (ptop + f * pu)) / pu
            line += f'   photo {pd:+.2f} unit ({pd * u:+.1f} mm at the sculpt\'s scale)'
        print(line)
    print('  The ear sits between the brow and nose base lines.' + ('  + above the ideal line, - below.' if measured else ''))
    out['_ideal'] = ideal
    if ph:
        out['_photo_ideal'] = {k: ptop + f * pu for k, f in lv.items()}
    return out


def compare(lm, opt):
    """Levels of the photo brought to the sculpt with one scale; prints the table."""
    if not isinstance(opt.get('photo'), str):
        return {}
    ph = {k: float(v) for k, v in (kv.split('=') for kv in opt['photo'].split(','))}
    if isinstance(opt.get('anchors'), str):
        a1, a2 = opt['anchors'].split(',')
    else:
        a1, a2 = ('top' if 'top' in ph else 'brow'), 'chin'
    if not all(k in ph and k in lm for k in (a1, a2)):
        sys.exit(f'anchors {a1}, {a2}: each must be in --photo and found on the sculpt')
    s = (lm[a2]['y'] - lm[a1]['y']) / (ph[a2] - ph[a1])
    tol = float(opt.get('tol', 2))
    print(f'photo, anchored on {a1} and {a2}: {abs(s):.3f} mm per photo pixel')
    out = {'_photo': ph}
    for k in NAMES:
        if k in ph and k not in (a1, a2):
            t = lm[a1]['y'] + s * (ph[k] - ph[a1])
            if k not in lm:
                print(f'  {k:<11} photo y {t:7.1f}  not found on the sculpt')
                continue
            d = lm[k]['y'] - t
            out[k] = {'target': round(t, 1), 'diff': round(d, 1), 'far': abs(d) > tol}
            print(f"  {k:<11} sculpt {lm[k]['y']:7.1f}  photo {t:7.1f}  " + (f"{abs(d):.1f} mm too {'high' if d > 0 else 'low'}" if abs(d) > tol else f'within {tol:g} mm'))
    return out


def main(a):
    cmd = a[0] if a else 'measure'
    pos = [x for x in a[1:] if not x.startswith('--')]
    port = int(pos[0]) if pos and pos[0].isdigit() else 48765
    opt = {a[i][2:]: (a[i + 1] if i + 1 < len(a) and not a[i + 1].startswith('--') else True) for i in range(len(a)) if a[i].startswith('--')}
    if cmd == 'clear':
        print(call(port, 'set_guides', {'guides': []})[0][0])
        try:
            call(port, 'set_reference_marks', {'marks': []})
        except SystemExit:
            pass  # no photo, or a server without marks
        return
    mesh = int(opt['mesh']) if 'mesh' in opt else None
    lm, notes, b = landmarks(port, mesh)
    if isinstance(opt.get('chin'), str):
        lm['chin'] = {'y': float(opt['chin'])}
        notes.append('chin at the height given with --chin')
    elif 'chin' not in lm and isinstance(opt.get('canon'), str):
        # A sphere or an egg: the ideal head runs to the bottom of the mesh as seen from the front.
        lm['chin'] = {'y': round(min(p[1] for p in column(port, lm['mesh'], lm['midline_x'], b)), 1)}
        notes.append('no chin found: the ideal head runs from the top to the bottom of the mesh (--chin Y for another height)')
    if 'chin' in lm:
        lm['top_to_chin'] = round(lm['top']['y'] - lm['chin']['y'], 1)
    if cmd == 'measure' and opt.get('json'):
        print(json.dumps({'landmarks': lm, 'notes': notes})); return
    print(f"mesh {lm['mesh']}, face midline x = {lm['midline_x']} mm, top to chin {lm.get('top_to_chin', '?')} mm")
    for k in NAMES:
        if k in lm:
            v = lm[k]
            print(f"  {k:<11} y {v['y']:7.1f}" + (f"  z {v['z']:6.1f}" if 'z' in v else ' ' * 10) + (f"  {v['frac']:.3f} of top-chin" if 'frac' in v else '') + ('  (approx)' if v.get('approx') else ''))
    for n in notes:
        print('  note:', n)
    if isinstance(opt.get('canon'), str):
        ph = {k: float(v) for k, v in (kv.split('=') for kv in opt['photo'].split(','))} if isinstance(opt.get('photo'), str) else None
        off = canon(lm, opt, ph)
    else:
        off = compare(lm, opt)
        ph = off.pop('_photo', None)
    ideal = off.pop('_ideal', None)
    photo_ideal = off.pop('_photo_ideal', None)
    if cmd != 'draw':
        return
    x0, guides = lm['midline_x'], []
    wrap = float(opt.get('wrap', 95))

    def across(y):
        """One line from the left end over the midline to the right end, and its midline point."""
        sides = around(port, lm['mesh'], b, x0, y, wrap)
        if not sides:
            return None, None
        line = sides[1][::-1] + sides[0][1:] if len(sides) == 2 else sides[0]
        return line, sides[0][0]

    # Each line grows from left to right on screen. The sculpt's levels are labelled at their right
    # end, the ideal and photo lines at their left end, so the labels do not fall on each other.
    # Against an ideal head only the anchors are drawn from the sculpt, unless asked: on a blockout the
    # features are not there yet to be found, and a level found wrong only confuses the ideal lines.
    show = not ideal or opt.get('with-levels') or ph
    for k in (opt['levels'].split(',') if isinstance(opt.get('levels'), str) else LEVELS):
        if k not in lm or (not show and k != 'chin'):
            continue
        # At the chin's lowest point the plane only grazes its underside: draw the line just above.
        y = lm[k]['y'] + (3 if k == 'chin' else 0)
        o = off.get(k)
        line, dot = across(y)
        if line:
            guides.append({'points_mm': line, 'color': 'orange' if not o or o['far'] else 'green', 'dot': dot,
                           'label': k.replace('_', ' ') + (' ok' if o and not o['far'] else ''), 'label_at_end': True})
        if o and o['far'] and not ideal:
            yt = o['target'] + (3 if k == 'chin' else 0)
            line, _ = across(yt)
            if line:
                guides.append({'points_mm': line, 'color': 'blue', 'label': f"photo: {abs(o['diff']):.1f} mm {'lower' if o['diff'] > 0 else 'higher'}"})
            z = lm[k]['z'] + 8
            guides.append({'points_mm': [[x0, y, z], [x0, yt, z]], 'color': 'blue', 'arrow': True})
    if ideal:
        for k, y in ideal.items():
            if k == 'chin':
                continue  # the chin is an anchor: its ideal line is the sculpt's own
            line, dot = across(y)
            if line:
                guides.append({'points_mm': line, 'color': 'yellow', 'dot': dot, 'label': k.replace('_', ' ') + ' (ideal)'})
    # The midline last, growing from the chin over the crown, then a dot where each line meets it.
    if not opt.get('no-midline') and 'chin' in lm:
        prof = [p for p in column(port, lm['mesh'], x0, b) if p[1] >= lm['chin']['y'] - 1 and p[4] < 0.7]
        prof = prof[:next((i + 1 for i in range(len(prof) - 1) if prof[i][2] - prof[i + 1][2] > 12), len(prof))]
        crown = [p for p in column(port, lm['mesh'], x0, b, 'top') if p[4] >= 0.7]
        zc = (b['min_mm'][2] + b['max_mm'][2]) / 2
        yc = lm['nose_tip']['y'] if 'nose_tip' in lm else (lm['top']['y'] + lm['chin']['y']) / 2
        mid = sorted(prof + crown, key=lambda p: math.atan2(p[1] - yc, p[2] - zc))
        mid = [p for p in mid if p[1] >= lm['chin']['y'] - 1]
        guides.append({'points_mm': [[x0, round(p[1], 1), round(p[2], 1)] for p in mid[::2]], 'color': 'orange'})
        if ideal and mid:
            t = max(mid, key=lambda p: p[1])
            guides.append({'points_mm': [[x0, round(t[1], 1), round(t[2], 1)]], 'color': 'orange', 'label': 'top'})
    for g in [g for g in guides if g.get('dot')]:
        guides.append({'points_mm': [g.pop('dot')], 'color': g['color']})
    if not guides:
        sys.exit('Nothing to draw: the guides on screen are left as they are.')
    print(call(port, 'set_guides', {'guides': guides})[0][0])
    if ph:
        mark_photo(port, ph, off, opt, photo_ideal)


if __name__ == '__main__':
    main(sys.argv[1:])
