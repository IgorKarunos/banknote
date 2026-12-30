"""Распознавание российских банкнот с веб-камеры."""
import argparse

import cv2 as cv

from detector import BanknoteDetector
from live import Live


def draw_results(frame, results):
    h, w = frame.shape[:2]
    colors = [(83,230,110), (255,207,75), (50,188,255), (238,130,250), (88,239,235)]
    tags = []
    for i, (label, _, box) in enumerate(results):
        color = colors[i % len(colors)]
        cv.polylines(frame, [box], True, color, 2, cv.LINE_AA)
        cx, cy = map(int, box.mean(axis=0))
        text = label if len(results) > 1 else label + " RUB"
        width = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, .58, 2)[0][0]+12
        x = max(0, min(w-width, cx-width//2))
        # В веере подписи могут пересекаться. Ищем свободную строку рядом с центром купюры.
        options = range(40, h-49, 29)
        available = [y for y in options if all(y != ty or x+width+3 < tx or tx+tw+3 < x
                                                for tx, ty, tw, *_ in tags)]
        y = min(available or options, key=lambda pos: abs(pos+12-cy), default=40)
        tags.append((x, y, width, text, color))
        cv.line(frame, (cx,cy), (x+width//2,y+12), color, 2)
    for x, y, width, text, color in tags:
        cv.rectangle(frame, (x,y), (x+width,y+24), color, -1)
        cv.putText(frame, text, (x+6,y+18), cv.FONT_HERSHEY_SIMPLEX, .58, (0,0,0), 2, cv.LINE_AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0, help="Номер камеры")
    camera = parser.parse_args().camera
    detector = BanknoteDetector()
    refs = detector.load_refs()
    if not refs:
        raise RuntimeError("В папке references нет эталонов банкнот.")

    cap = cv.VideoCapture(camera)
    live = Live(detector.detect)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Нет кадра с камеры. Проверьте доступ и номер --camera.")
            h, w = frame.shape[:2]
            # Ограничиваем размер кадра, чтобы не замедлять поиск точек на HD-камерах.
            if w > 960:
                frame = cv.resize(frame, (960, round(960 * h / w)))

            results = live.update(frame, refs)
            draw_results(frame, results)
            cv.imshow("Banknote", frame)
            key = cv.waitKey(1) & 255
            if key in (27, ord("q")) or cv.getWindowProperty("Banknote", cv.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        live.close()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
