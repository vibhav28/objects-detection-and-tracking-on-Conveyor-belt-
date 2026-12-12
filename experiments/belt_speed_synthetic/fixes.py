import sys, json; sys.argv = ['x', '/dev/null']
exec(open('belt_sim.py').read().split('rows = []')[0])
K = np.ones((55, 55), np.uint8)   # dilate by LK half-window (10) + max motion (17) on each side
def lk2(a, b, m):
    fm = cv2.bitwise_not(cv2.dilate(m, K))
    p0 = cv2.goodFeaturesToTrack(a, 200, 0.01, 7, mask=fm)
    if p0 is None or len(p0) < 8: return None, 0, None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, winSize=(21, 21), maxLevel=3)
    g = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0 - pb, axis=2).ravel() < 0.5)
    if g.sum() < 8: return None, int(g.sum()), None
    dx = (p1 - p0)[g][:, 0, 0]; med = float(np.median(dx))
    return med, int(g.sum()), float(np.median(np.abs(dx - med)))
def band_phase(a, b):          # object-free belt margin: rows 155-199 (outside the product lane)
    a, b = a[155:].astype(np.float32), b[155:].astype(np.float32)
    (dx, _), r = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)); return dx, r
out = []
for kind in ["textured", "faint", "plain", "plain+tape"]:
    belt = belt_texture(kind)
    for wo in [False, True]:
        objs = [(-300 + 230 * i, 40, 130, 110) for i in range(8)] if wo else []
        prev, pm = frame(belt, 0, objs); L = []; P = []
        for t in range(1, N):
            cur, cm = frame(belt, t, objs); L.append(lk2(prev, cur, pm)); P.append(band_phase(prev, cur)); prev, pm = cur, cm
        ok = [x for x in L if x[0] is not None]
        e = lambda v: round(100 * (v - V) / V, 1)
        out.append(dict(belt=kind, objects=wo, lk=e(np.median([x[0] for x in ok])) if ok else None, lk_cov=round(len(ok)/len(L),2),
            lk_mad=round(float(np.median([x[2] for x in ok])), 2) if ok else None, pts=int(np.median([x[1] for x in L])),
            band=e(np.median([p[0] for p in P])), band_resp=round(float(np.median([p[1] for p in P])), 3)))
        print(out[-1], flush=True)
json.dump(out, open('fixes.json', 'w'), indent=1)
