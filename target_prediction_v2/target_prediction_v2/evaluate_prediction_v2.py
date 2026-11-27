#!/usr/bin/env python3
import csv
import argparse
import bisect
import math
import numpy as np
def load_tracks(path):
    ts, xs, ys = [], [], []
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            ts.append(float(row['t']))
            xs.append(float(row['x']))
            ys.append(float(row['y']))
    order = np.argsort(ts)
    ts = np.array(ts)[order]
    xs = np.array(xs)[order]
    ys = np.array(ys)[order]
    return ts, xs, ys
def nearest_index(ts, target):
    i = bisect.bisect_left(ts, target)
    if i == 0:
        return 0
    if i >= len(ts):
        return len(ts) - 1
    if abs(ts[i] - target) < abs(ts[i - 1] - target):
        return i
    return i - 1
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracks', required=True)
    ap.add_argument('--preds', required=True)
    ap.add_argument('--tol', type=float, default=0.08,
                    help='允许的时间匹配误差，秒')
    args = ap.parse_args()
    ts, xs, ys = load_tracks(args.tracks)
    errors = []
    with open(args.preds) as f:
        r = csv.DictReader(f)
        for row in r:
            t_cap = float(row['t_capture'])
            xp = float(row['x_pred'])
            yp = float(row['y_pred'])
            t_lead = float(row['T_lead'])
            t_target = t_cap + t_lead
            idx = nearest_index(ts, t_target)
            if abs(ts[idx] - t_target) > args.tol:
                continue
            ex = xp - xs[idx]
            ey = yp - ys[idx]
            errors.append(math.hypot(ex, ey))
    if not errors:
        print('没有匹配到有效预测样本。检查时间戳和 T_lead。')
        return
    errors = np.array(errors)
    print(f'匹配样本: {len(errors)}')
    print(f'平均误差: {errors.mean():.2f} px')
    print(f'中位误差: {np.median(errors):.2f} px')
    print(f'标准差:   {errors.std():.2f} px')
    print(f'P90:      {np.percentile(errors, 90):.2f} px')
    print(f'最大误差: {errors.max():.2f} px')
if __name__ == '__main__':
    main()
