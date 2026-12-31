"use client";
import { useEffect, useRef } from "react";

// Project a rippling sphere of filaments. The same surface turns into the side waves.
export default function Orb({ active = false }: { active?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!;
    const c = canvas.getContext("2d");
    if (!c) return;
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    let last = 0,
      frame = 0,
      w = 0,
      h = 0;
    const tau = 2 * Math.PI;
    function draw(t: number) {
      if (!c || !w || !h) return;
      const r = Math.min(h * 0.347, w * 0.2),
        mid = w / 2,
        y0 = h * 0.51;
      c.globalCompositeOperation = "source-over";
      c.clearRect(0, 0, w, h);
      c.globalCompositeOperation = "lighter";
      const glow = (x: number, y: number, radius: number, color: string) => {
        const g = c.createRadialGradient(x, y, 0, x, y, radius);
        g.addColorStop(0, color);
        g.addColorStop(1, "transparent");
        c.fillStyle = g;
        c.fillRect(x - radius, y - radius, 2 * radius, 2 * radius);
      };
      glow(mid, y0, r * 2.1, "rgba(95,53,206,.26)");
      glow(mid - r * 0.42, y0 + r * 0.25, r * 1.1, "rgba(55,89,224,.14)");
      const wave = c.createLinearGradient(0, 0, w, 0);
      for (const [n, col] of [
        [0, "transparent"],
        [0.22, "#8169f026"],
        [0.4, "#9b78fa52"],
        [0.5, "#8454f000"],
        [0.63, "#aa78fa42"],
        [0.78, "#6c78ef24"],
        [1, "transparent"],
      ] as const)
        wave.addColorStop(n, col);
      c.strokeStyle = wave;
      c.lineWidth = 0.64;
      for (let j = 0; j < 32; j++) {
        const f = j / 31 - 0.5;
        c.beginPath();
        for (let x = 0; x <= w; x += 3) {
          const d = (x - mid) / r;
          const y =
            y0 +
            r *
              (0.32 * Math.sin(d * 1.15 + t + f * 1.9) +
                0.22 * Math.sin(d * 1.93 - t * 0.7 - f * 1.5) +
                f * 0.55 * Math.sin(d * 0.75 + t * 0.55) +
                0.21);
          if (x === 0) c.moveTo(x, y);
          else c.lineTo(x, y);
        }
        c.stroke();
      }
      const colorful = c.createLinearGradient(
        mid - r,
        y0 + r * 0.25,
        mid + r,
        y0 - r * 0.25,
      );
      colorful.addColorStop(0, "#65afff");
      colorful.addColorStop(0.33, "#8070ff");
      colorful.addColorStop(0.66, "#b17aff");
      colorful.addColorStop(1, "#ed9fff");
      c.strokeStyle = colorful;
      c.fillStyle = colorful;
      const angle = 0.44 * Math.sin(t * 0.42) - 0.35;
      const sa = Math.sin(angle),
        ca = Math.cos(angle);
      for (let k = 0; k < 78; k++) {
        const a = (k / 77) * Math.PI;
        const b = Math.cos(a),
          v = Math.sin(a);
        c.beginPath();
        for (let j = 0; j <= 156; j++) {
          const u = (tau * j) / 156;
          const rad =
            1 +
            0.12 * Math.sin(3 * u + 4 * a + t) * v +
            0.079 * Math.cos(2 * u - 5 * a - t * 1.4) * v;
          const x = Math.cos(u) * v * rad,
            z = Math.sin(u) * v * rad;
          const y =
            b * (0.98 + 0.07 * Math.sin(t + 2 * a)) +
            v * 0.22 * Math.sin(2 * u + 3 * a + t * 0.72);
          const yy = y * 0.92 + z * 0.39;
          const px = mid + r * (x * ca - yy * sa),
            py = y0 + r * (x * sa + yy * ca);
          if (j === 0) c.moveTo(px, py);
          else c.lineTo(px, py);
          if (j % 2 === 0 && k % 2 === 0) {
            c.globalAlpha = 0.27 + 0.3 * (0.5 + z * 0.5);
            c.fillRect(px, py, 1.25, 1.25);
          }
        }
        c.globalAlpha = 0.19 + 0.18 * (1 + Math.sin(a * 9 + t)) * 0.5;
        c.lineWidth = 0.7;
        c.stroke();
      }
      c.globalAlpha = 1;
      for (let j = 1; j < 155; j++) {
        const x =
          mid +
          Math.sin(j * 1247.3) *
            r *
            (1.26 + Math.abs(Math.sin(j * 13.79)) * 2.85);
        const y =
          y0 + r * (Math.cos(j * 4.3425) * 1.22 + 0.13 * Math.sin(t + j));
        const size = j % 11 === 0 ? 1.85 : 1;
        c.globalAlpha = 0.24 + (0.54 * (Math.sin(t + j) + 1)) / 2;
        c.fillRect(x, y, size, size);
      }
      c.globalAlpha = 1;
    }
    const animate = (now: number) => {
      if (now - last > 40 && !document.hidden) {
        draw(now * (active ? 0.001 : 0.00029));
        last = now;
      }
      if (!media.matches) frame = requestAnimationFrame(animate);
    };
    function resize() {
      w = canvas.clientWidth;
      h = canvas.clientHeight;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = w * ratio;
      canvas.height = h * ratio;
      c!.setTransform(ratio, 0, 0, ratio, 0, 0);
      draw(0);
    }
    const observe = new ResizeObserver(resize);
    observe.observe(canvas);
    resize();
    frame = requestAnimationFrame(animate);
    return () => {
      observe.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [active]);
  return <canvas ref={ref} className="orb" aria-hidden="true" />;
}
