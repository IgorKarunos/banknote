"""Поиск банкнот в кадре по локальным признакам."""
from pathlib import Path

import cv2 as cv
import numpy as np


ROOT = Path(__file__).resolve().parent / "references"


class References(list):
    def build(self):
        self.index = cv.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
        if self:
            self.index.add([r[-1] for r in self])
            self.index.train()


class BanknoteDetector:
    """Выделяет признаки банкнот и сопоставляет их с эталонами."""

    def __init__(self):
        self.sift = cv.SIFT_create(nfeatures=1150, contrastThreshold=.018)
        self.matcher = cv.BFMatcher(cv.NORM_L2)
        self.clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _features(self, image):
        # Выравниваем локальный контраст и на эталонах, и на кадрах с камеры.
        gray = self.clahe.apply(cv.cvtColor(image, cv.COLOR_BGR2GRAY))
        points, desc = self.sift.detectAndCompute(gray, None)
        if desc is not None:
            # RootSIFT — нормируем каждый дескриптор по сумме и берём корень.
            desc = np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-8))
        return np.float32([p.pt for p in points]), desc

    def load_refs(self):
        refs = References()
        for path in sorted(ROOT.glob("*/*")):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            image = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Ошибка чтения {path}")
            scale = 520 / max(image.shape[:2])
            if scale < 1:
                image = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            h, w = image.shape[:2]
            pts, desc = self._features(image)
            if len(pts) < 12:
                continue
            # Мелкий масштаб имитирует потерю деталей при удалении от камеры.
            small = cv.resize(image, None, fx=.52, fy=.52, interpolation=cv.INTER_AREA)
            extra, vectors = self._features(cv.GaussianBlur(small, (3,3), .65))
            pts, desc = pts[:900], desc[:900]
            if len(extra):
                # Переводим точки уменьшенной копии в координаты основного эталона.
                pts = np.vstack((pts, extra[:400] * [w/small.shape[1], h/small.shape[0]])).astype(np.float32)
                desc = np.vstack((desc, vectors[:400]))
            refs.append((path.parent.name, w, h, pts, desc))
        refs.build()
        return refs

    @staticmethod
    def _locate(src, dst, w, h, shape):
        # При малом числе точек ограничиваем число степеней свободы модели.
        H, W = shape[:2]
        corners = np.float32([[[0, 0], [w, 0], [w, h], [0, h]]])
        for projective in (True, False):
            if projective:
                matrix, mask = cv.findHomography(src, dst, cv.USAC_FAST, 3.5, maxIters=600)
            else:
                matrix, mask = cv.estimateAffinePartial2D(src, dst, ransacReprojThreshold=4.0)
                if matrix is not None:
                    matrix = np.vstack((matrix, [0, 0, 1]))
            if matrix is None:
                continue
            good = mask.ravel().astype(bool)
            count = int(good.sum())
            if count < (12 if projective else 8):
                continue
            if len(np.unique(np.round(dst[good]/3), axis=0)) < 7:
                continue
            # По точкам на одном маленьком фрагменте трудно оценить положение углов.
            spread = cv.contourArea(cv.convexHull(src[good])) / (w*h)
            if spread < (.19 if projective else .018):
                continue
            box = cv.perspectiveTransform(corners, matrix)[0]
            if not np.isfinite(box).all() or not cv.isContourConvex(box):
                continue
            area = cv.contourArea(box, oriented=True)
            if not .008*H*W < area < 1.4*H*W:
                continue
            edges = np.linalg.norm(np.roll(box,-1,axis=0)-box,axis=1)
            ratio = (edges[0]+edges[2])/(edges[1]+edges[3])*h/w
            if not .55 < ratio < 1.8 or np.max(edges/np.roll(edges,2)) > 1.8:
                continue
            if count < 11 and (spread < .022 or area < .035 * H * W):
                continue
            if area < .55 * edges.max() * edges.min():
                continue
            return count, box, good
        return None

    def detect(self, frame, refs):
        if not refs:
            return []
        points, descriptors = self._features(frame)
        if len(points) < 8:
            return []
        votes = np.zeros(len(refs))
        for group in refs.index.knnMatch(descriptors, k=4):
            for m in group[:3]:
                votes[m.imgIdx] += max(0., 1 - m.distance/(group[-1].distance+1e-8))**2
        candidates = []
        for rank, idx in enumerate(np.argsort(-votes)[:10]):
            # Вторую пятёрку эталонов проверяем, только если уже нашли разные номиналы.
            if rank == 5 and len({c[0] for c in candidates}) < 2:
                break
            label, w, h, pts, desc = refs[idx]
            pairs = self.matcher.knnMatch(descriptors, desc, k=2)
            # Отбрасываем неоднозначные пары, где два ближайших соседа почти равноценны.
            matches = [a for a,b in pairs if a.distance < .85*b.distance]
            if len(matches) < 8:
                continue
            src = pts[[m.trainIdx for m in matches]]
            ids = np.array([m.queryIdx for m in matches])
            dst = points[ids]
            while len(src) >= 8:
                result = self._locate(src, dst, w, h, frame.shape)
                if result is None:
                    break
                count, box, good = result
                # Требуем независимые точки, а не разные ориентации одной детали.
                unique = np.unique(np.round(src[good]/4), axis=0)
                if len(unique) >= max(6, .45*count):
                    candidates.append((label, count, box, set(ids[good])))
                # Среди оставшихся точек может быть ещё одна купюра того же номинала.
                ids = ids[~good]
                src, dst = src[~good], dst[~good]
        # В веере контуры перекрываются, но видимые признаки относятся к разным купюрам.
        selected = []
        for label, count, box, support in sorted(candidates, key=lambda x: -x[1]):
            duplicate = False
            for _, _, other, used in selected:
                shared = len(support & used) / count
                intersection = cv.intersectConvexConvex(box, other)[0]
                union = cv.contourArea(box) + cv.contourArea(other) - intersection
                if intersection > 0 and count < 0.3 * len(used):
                    outside = sum(cv.pointPolygonTest(other, tuple(map(float, points[i])), False) < 0
                                  for i in support)
                    if outside < 4:
                        duplicate = True
                        break
                if shared > .25 or intersection > .76 * union:
                    duplicate = True
                    break
            if not duplicate:
                selected.append((label, count, box, support))
        return [(label, count, box.round().astype(np.int32)) for label,count,box,_ in selected]
