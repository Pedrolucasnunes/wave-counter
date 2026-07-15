#!/usr/bin/env python3
"""
wave_counter.py — Protótipo: contador de ondas / analisador de sets de surf
============================================================================

Pipeline:
  1. Você seleciona uma ROI (região da arrebentação) com o mouse.
  2. Pontos de referência estáveis (costa/horizonte, FORA da ROI) são
     rastreados com fluxo óptico (Lucas-Kanade) para estimar o movimento
     global da câmera — a ROI é realinhada frame a frame ("anti-tremor").
  3. Máscara HSV detecta espuma branca dentro da ROI (calibrável ao vivo
     com trackbars).
  4. A % de espuma vira uma série temporal; um detector com histerese
     conta ondas; gaps longos separam os sets.

Uso:
  python wave_counter.py --source praia.mp4          # vídeo gravado
  python wave_counter.py --source 0                  # webcam
  python wave_counter.py --source praia.mp4 --csv out.csv

Teclas durante a execução:
  q  — sair            r  — redefinir ROI
  c  — mostrar/ocultar máscara de espuma (debug)
  espaço — pausar/continuar
"""

import argparse
import csv
import sys
import time
from collections import deque

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Parâmetros padrão (todos ajustáveis por CLI ou trackbar)
# ----------------------------------------------------------------------------
DEFAULTS = dict(
    # Máscara HSV para espuma: baixa saturação + alto brilho
    h_min=0, h_max=179,
    s_min=0, s_max=60,
    v_min=190, v_max=255,
    # Detector de ondas (histerese sobre a % de espuma suavizada)
    foam_on=6.0,     # % de espuma p/ INICIAR uma onda
    foam_off=3.0,    # % de espuma p/ ENCERRAR a onda (deve ser < foam_on)
    min_wave_gap=1.5,   # s mínimos entre ondas distintas
    set_gap=10.0,       # s sem ondas => fecha o set atual
    smooth_window=9,    # frames na média móvel da série de espuma
    # Estabilização
    max_shake_px=40.0,  # deslocamento médio (px) acima disso => frame descartado
    refeature_every=90, # re-detectar pontos de referência a cada N frames
)


# ----------------------------------------------------------------------------
# Seleção de ROI com o mouse
# ----------------------------------------------------------------------------
def select_roi(frame):
    """Retângulo desenhado pelo usuário sobre a zona de arrebentação."""
    print("\n[ROI] Desenhe um retângulo sobre a faixa onde as ondas quebram.")
    print("[ROI] ENTER/ESPAÇO confirma, C cancela e tenta de novo.\n")
    while True:
        r = cv2.selectROI("Selecione a ROI (arrebentacao)", frame,
                          showCrosshair=True, fromCenter=False)
        cv2.destroyWindow("Selecione a ROI (arrebentacao)")
        x, y, w, h = r
        if w > 10 and h > 10:
            return np.array([x, y, w, h], dtype=np.float32)
        print("[ROI] Seleção inválida, tente novamente.")


# ----------------------------------------------------------------------------
# Estabilização: rastreia pontos FORA da ROI e estima o deslocamento global
# ----------------------------------------------------------------------------
class Stabilizer:
    """Compensa o tremor da câmera realinhando a ROI via fluxo óptico.

    A ideia: features estáveis (prédios, coqueiros, linha do horizonte)
    ficam fora da ROI. Se eles se moveram (dx, dy), foi a CÂMERA que se
    moveu — então movemos a ROI junto, mantendo-a "colada" na cena real.
    """

    LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                               30, 0.01))

    def __init__(self, first_gray, roi, refeature_every):
        self.refeature_every = refeature_every
        self.prev_gray = first_gray
        self.roi = roi.copy()          # ROI "viva", realinhada a cada frame
        self.frame_idx = 0
        self.last_shake = 0.0
        self._detect_features(first_gray)

    def _feature_mask(self, gray):
        """Máscara que EXCLUI a ROI (água) — queremos referências fixas."""
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        x, y, w, h = self.roi.astype(int)
        pad = 15
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1 = min(x + w + pad, gray.shape[1])
        y1 = min(y + h + pad, gray.shape[0])
        mask[y0:y1, x0:x1] = 0
        return mask

    def _detect_features(self, gray):
        self.points = cv2.goodFeaturesToTrack(
            gray, maxCorners=120, qualityLevel=0.01, minDistance=12,
            mask=self._feature_mask(gray))

    def update(self, gray):
        """Retorna (dx, dy, shake, ok). Realinha self.roi internamente."""
        self.frame_idx += 1
        dx = dy = 0.0
        ok = True

        if self.points is None or len(self.points) < 8:
            self._detect_features(self.prev_gray)

        if self.points is not None and len(self.points) >= 8:
            new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.points, None, **self.LK_PARAMS)
            good_new = new_pts[status.flatten() == 1]
            good_old = self.points[status.flatten() == 1]

            if len(good_new) >= 8:
                deltas = (good_new - good_old).reshape(-1, 2)
                # Mediana é robusta a outliers (ex.: um pássaro passando)
                dx, dy = np.median(deltas, axis=0)
                self.last_shake = float(np.median(
                    np.linalg.norm(deltas, axis=1)))
                self.points = good_new.reshape(-1, 1, 2)
            else:
                ok = False
        else:
            ok = False

        if ok:
            self.roi[0] += dx
            self.roi[1] += dy

        # Re-detecta referências periodicamente (features "morrem" com o tempo)
        if self.frame_idx % self.refeature_every == 0:
            self._detect_features(gray)

        self.prev_gray = gray
        return dx, dy, self.last_shake, ok

    def roi_int(self, shape):
        """ROI como inteiros, limitada às bordas do frame."""
        h_img, w_img = shape[:2]
        x, y, w, h = self.roi
        x = int(np.clip(x, 0, w_img - 2))
        y = int(np.clip(y, 0, h_img - 2))
        w = int(np.clip(w, 2, w_img - x))
        h = int(np.clip(h, 2, h_img - y))
        return x, y, w, h


# ----------------------------------------------------------------------------
# Detector de ondas/sets sobre a série temporal de espuma
# ----------------------------------------------------------------------------
class WaveDetector:
    """Conta ondas com histerese e agrupa em sets por intervalo de silêncio."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.smooth = deque(maxlen=cfg["smooth_window"])
        self.in_wave = False
        self.last_wave_t = -1e9
        self.wave_times = []
        self.sets = []            # cada item: lista de timestamps de ondas
        self.current_set = []

    @property
    def wave_count(self):
        return len(self.wave_times)

    @property
    def set_count(self):
        return len(self.sets) + (1 if self.current_set else 0)

    def update(self, foam_pct, t):
        self.smooth.append(foam_pct)
        val = float(np.mean(self.smooth))

        new_wave = False
        if not self.in_wave:
            if (val >= self.cfg["foam_on"]
                    and (t - self.last_wave_t) >= self.cfg["min_wave_gap"]):
                self.in_wave = True
                self.last_wave_t = t
                self.wave_times.append(t)
                new_wave = True
        else:
            if val <= self.cfg["foam_off"]:
                self.in_wave = False

        # Fecha o set se o mar ficou quieto por muito tempo
        if (self.current_set
                and (t - self.current_set[-1]) > self.cfg["set_gap"]
                and not self.in_wave):
            self.sets.append(self.current_set)
            self.current_set = []

        if new_wave:
            self.current_set.append(t)

        return val, new_wave

    def summary(self):
        all_sets = self.sets + ([self.current_set] if self.current_set else [])
        lines = [f"Ondas totais: {self.wave_count}",
                 f"Sets: {len(all_sets)}"]
        for i, s in enumerate(all_sets, 1):
            lines.append(f"  Set {i}: {len(s)} onda(s)")
        if len(all_sets) >= 2:
            gaps = [all_sets[i + 1][0] - all_sets[i][-1]
                    for i in range(len(all_sets) - 1)]
            lines.append(f"Intervalo médio entre sets: {np.mean(gaps):.0f}s")
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# Trackbars de calibração HSV
# ----------------------------------------------------------------------------
CTRL_WIN = "Calibracao (espuma)"


def make_trackbars(cfg):
    cv2.namedWindow(CTRL_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CTRL_WIN, 420, 340)
    nop = lambda _v: None
    for name, key, maxv in [
        ("H min", "h_min", 179), ("H max", "h_max", 179),
        ("S min", "s_min", 255), ("S max", "s_max", 255),
        ("V min", "v_min", 255), ("V max", "v_max", 255),
    ]:
        cv2.createTrackbar(name, CTRL_WIN, int(cfg[key]), maxv, nop)
    cv2.createTrackbar("Espuma ON x10", CTRL_WIN,
                       int(cfg["foam_on"] * 10), 300, nop)
    cv2.createTrackbar("Espuma OFF x10", CTRL_WIN,
                       int(cfg["foam_off"] * 10), 300, nop)


def read_trackbars(cfg):
    cfg["h_min"] = cv2.getTrackbarPos("H min", CTRL_WIN)
    cfg["h_max"] = cv2.getTrackbarPos("H max", CTRL_WIN)
    cfg["s_min"] = cv2.getTrackbarPos("S min", CTRL_WIN)
    cfg["s_max"] = cv2.getTrackbarPos("S max", CTRL_WIN)
    cfg["v_min"] = cv2.getTrackbarPos("V min", CTRL_WIN)
    cfg["v_max"] = cv2.getTrackbarPos("V max", CTRL_WIN)
    cfg["foam_on"] = cv2.getTrackbarPos("Espuma ON x10", CTRL_WIN) / 10.0
    cfg["foam_off"] = min(cv2.getTrackbarPos("Espuma OFF x10", CTRL_WIN) / 10.0,
                          cfg["foam_on"] - 0.1)


# ----------------------------------------------------------------------------
# Máscara de espuma dentro da ROI
# ----------------------------------------------------------------------------
def foam_percentage(frame, roi, cfg):
    x, y, w, h = roi
    crop = frame[y:y + h, x:x + w]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lo = np.array([cfg["h_min"], cfg["s_min"], cfg["v_min"]])
    hi = np.array([cfg["h_max"], cfg["s_max"], cfg["v_max"]])
    mask = cv2.inRange(hsv, lo, hi)
    # Limpa ruído pontual (respingo, reflexo isolado)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8))
    pct = 100.0 * cv2.countNonZero(mask) / mask.size
    return pct, mask


# ----------------------------------------------------------------------------
# Overlay de status no frame
# ----------------------------------------------------------------------------
def draw_overlay(frame, roi, det, foam_val, shake, shake_limit, dropped):
    x, y, w, h = roi
    color = (0, 200, 0) if not det.in_wave else (0, 80, 255)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    lines = [
        f"Ondas: {det.wave_count}   Sets: {det.set_count}",
        f"Espuma: {foam_val:4.1f}%   {'ONDA!' if det.in_wave else ''}",
        f"Tremor: {shake:4.1f}px" + ("  [FRAME DESCARTADO]" if dropped else ""),
    ]
    y0 = 28
    for line in lines:
        cv2.putText(frame, line, (12, y0), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, (12, y0), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 1, cv2.LINE_AA)
        y0 += 28

    if shake > shake_limit * 0.6:
        msg = "Segure firme o celular!"
        cv2.putText(frame, msg, (12, y0 + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Loop principal
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Contador de ondas (protótipo)")
    ap.add_argument("--source", default="0",
                    help="caminho do vídeo ou índice da webcam (padrão: 0)")
    ap.add_argument("--csv", default=None,
                    help="salvar série temporal de espuma em CSV")
    ap.add_argument("--max-shake", type=float,
                    default=DEFAULTS["max_shake_px"],
                    help="tremor (px) acima do qual o frame é descartado")
    args = ap.parse_args()

    cfg = dict(DEFAULTS)
    cfg["max_shake_px"] = args.max_shake

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Não consegui abrir a fonte de vídeo: {args.source!r}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    is_file = not str(args.source).isdigit()

    ok, first = cap.read()
    if not ok:
        sys.exit("Não consegui ler o primeiro frame.")

    roi0 = select_roi(first)
    gray0 = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    stab = Stabilizer(gray0, roi0, cfg["refeature_every"])
    det = WaveDetector(cfg)
    make_trackbars(cfg)

    csv_rows = []
    show_mask = False
    paused = False
    frame_n = 0
    t_start = time.time()

    print("\n[Executando] q=sair | r=nova ROI | c=mascara | espaco=pausa\n")

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            frame_n += 1
            # Timestamp: relógio do vídeo (arquivo) ou relógio real (webcam)
            t = frame_n / fps if is_file else time.time() - t_start

            read_trackbars(cfg)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _dx, _dy, shake, _ok = stab.update(gray)
            roi = stab.roi_int(frame.shape)

            dropped = shake > cfg["max_shake_px"]
            if not dropped:
                foam_pct, mask = foam_percentage(frame, roi, cfg)
                foam_val, _new = det.update(foam_pct, t)
            else:
                # Frame tremido demais: não mede, só mantém o estado
                foam_pct, mask = 0.0, None
                foam_val = float(np.mean(det.smooth)) if det.smooth else 0.0

            if args.csv:
                csv_rows.append((round(t, 3), round(foam_pct, 2),
                                 round(shake, 2), int(dropped),
                                 det.wave_count))

            draw_overlay(frame, roi, det, foam_val, shake,
                         cfg["max_shake_px"], dropped)
            cv2.imshow("Contador de Ondas", frame)
            if show_mask and mask is not None:
                cv2.imshow("Mascara de espuma", mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            roi0 = select_roi(frame)
            stab = Stabilizer(gray, roi0, cfg["refeature_every"])
        elif key == ord("c"):
            show_mask = not show_mask
            if not show_mask:
                cv2.destroyWindow("Mascara de espuma")
        elif key == ord(" "):
            paused = not paused

    cap.release()
    cv2.destroyAllWindows()

    print("\n===== RESUMO =====")
    print(det.summary())

    if args.csv and csv_rows:
        with open(args.csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["t_s", "foam_pct", "shake_px", "dropped", "waves"])
            wr.writerows(csv_rows)
        print(f"\nSérie temporal salva em: {args.csv}")


if __name__ == "__main__":
    main()
