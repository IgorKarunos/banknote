"""Стабилизация рамок и обработка без очереди устаревших кадров."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
import cv2 as cv
import numpy as np


@dataclass
class Track:
    label: str
    count: int
    box: np.ndarray
    hits: int = 1
    missed: int = 0
    confirmed: bool = False


class Stabilizer:
    def __init__(self):
        self.tracks = []

    def update(self, results):
        remaining = list(results)
        active = []
        for track in self.tracks:
            scale = np.linalg.norm(np.ptp(track.box, axis=0))
            choices = []
            for i, (label, _, box) in enumerate(remaining):
                if track.label != label:
                    continue
                distance = np.mean(np.linalg.norm(box-track.box, axis=1))
                if distance < .23 * scale:
                    choices.append((distance, i))
            if not choices:
                if track.confirmed and not track.missed and results:
                    track.missed = 1
                    active.append(track)
                continue
            distance, i = min(choices)
            _, count, box = remaining.pop(i)
            # Мелкое дрожание сглаживаем сильнее, за быстрым движением следуем сразу.
            alpha = np.clip(distance / (.10*scale+1e-6), .25, .92)
            track.box += alpha * (box-track.box)
            track.hits += 1
            track.missed = 0
            track.count = count
            # При слабом совпадении ждём третьего обнаружения, чтобы отсечь ложные рамки.
            track.confirmed |= track.hits >= (3 if count < 18 else 2)
            active.append(track)
        active.extend(Track(label, count, box.astype(np.float32)) for label,count,box in remaining)
        self.tracks = active
        return [(t.label,t.count,t.box.round().astype(np.int32)) for t in active if t.confirmed]


def gray_half(frame):
    return cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), None, fx=.5, fy=.5,
                     interpolation=cv.INTER_AREA)


class Live:
    def __init__(self, detector):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.detector = detector
        self.pending = None
        self.filter = Stabilizer()
        self.results = []
        self.last = None

    def close(self):
        self.pool.shutdown(wait=True)

    def update(self, frame, refs):
        gray = gray_half(frame)
        if self.pending is not None and self.pending.done():
            raw = self.pending.result()
            self.pending = None
            self.last = perf_counter()
            self.results = self.filter.update(raw)
            self.base = self.source
            self.points = cv.goodFeaturesToTrack(self.base, 240, .01, 4) if self.results else None
        # Пока детектор занят, пропускаем кадры без накопления очереди.
        if self.pending is None:
            self.source = gray
            self.pending = self.pool.submit(self.detector, frame.copy(), refs)
        if not self.results or self.points is None or perf_counter()-self.last > .6:
            return []
        # Компенсируем движение за время распознавания. Исходные точки
        # обновляются при каждом ответе детектора, ошибка не накапливается.
        pts, status, error = cv.calcOpticalFlowPyrLK(self.base,gray,self.points,None,
                                                    winSize=(15,15),maxLevel=2)
        ok = (status.ravel() == 1) & (error.ravel() < 22)
        before = self.points[ok,0]*2
        shifts = (pts[ok,0]*2-before)
        visible = []
        for label,count,box in self.results:
            mask = np.zeros_like(gray)
            cv.fillConvexPoly(mask,box//2,1)
            use = mask[(before[:,1]/2).astype(int),(before[:,0]/2).astype(int)] != 0
            if use.sum() < 4:
                continue
            # Медиана снижает влияние отдельных точек, которые сместились вместе с фоном.
            delta = np.median(shifts[use],axis=0)
            if np.linalg.norm(delta) < 2:
                delta[:] = 0
            visible.append((label,count,box+np.rint(delta).astype(np.int32)))
        return visible
