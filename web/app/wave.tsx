"use client";
import { useEffect, useRef } from "react";

// Project a folded sheet of particles, with depth-dependent highlights.
// Draw only on resize. The workspace stays still while users read a trace.
export default function Wave() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!,
      ctx = canvas.getContext("2d");
    if (!ctx) return;
    const draw = () => {
      const { width: w, height: h } = canvas.getBoundingClientRect();
      if (!w || !h) return;
      const scale = Math.min(2.5, Math.max(1.5, window.devicePixelRatio));
      canvas.width = Math.ceil(w * scale);
      canvas.height = Math.ceil(h * scale);
      ctx.scale(scale, scale);
      let seed = 86;
      const rand = () =>
        (seed = (1664525 * seed + 1013904223) >>> 0) / 4294967296;
      ctx.globalCompositeOperation = "lighter";
      const glow = (x: number, y: number, r: number, rgb: string) => {
        const g = ctx.createRadialGradient(x, y, 0, x, y, r);
        g.addColorStop(0, rgb);
        g.addColorStop(1, "transparent");
        ctx.fillStyle = g;
        ctx.fillRect(x - r, y - r, r * 2, r * 2);
      };
      glow(w * 0.65, h * 0.5, h * 0.65, "rgba(98,44,214,.18)");
      glow(w * 0.84, h * 0.29, h * 0.54, "rgba(80,63,181,.14)");
      const falloff = (x: number) =>
        Math.min(1, Math.max(0, (x - 0.025) * 3.4));
      for (let j = 0; j < 1500; j++) {
        const x = rand(),
          y = rand();
        ctx.fillStyle =
          "rgba(178,163,255," +
          rand() ** 3 * 0.62 * falloff(x) * Math.sin(Math.PI * y) +
          ")";
        const r = rand() * 1.45;
        ctx.fillRect(x * w, y * h, r, r);
      }
      for (let j = 0; j < 70; j++) {
        const z = j / 69,
          depth = Math.sin(z * Math.PI);
        const col =
          z < 0.25
            ? "115,112,255"
            : z < 0.58
              ? "150,99,252"
              : z < 0.85
                ? "188,151,255"
                : "192,191,255";
        const project = (x: number) => {
          const p = x + 0.119 * z;
          const crest = Math.exp(-((p - 0.747) ** 2) / 0.019);
          const trough = Math.exp(-((p - 0.489) ** 2) / 0.02);
          const first = Math.exp(-((p - 0.3) ** 2) / 0.015);
          return (
            h *
            0.78 *
            (0.57 +
              0.19 * trough -
              0.43 * crest -
              0.18 * first +
              0.18 * Math.cos(6.6 * p + z * 3.3) +
              0.29 * z +
              0.115 * Math.sin(16 * p + 3 * z))
          );
        };
        ctx.beginPath();
        for (let k = 0; k <= 230; k++) {
          const x = k / 230,
            y = project(x);
          ctx.lineTo(x * w, y);
        }
        ctx.lineWidth = 0.55;
        ctx.strokeStyle = "rgba(" + col + "," + (0.014 + 0.045 * depth) + ")";
        ctx.stroke();
        const columns = Math.max(110, w / 4.5);
        for (let k = 0; k < columns; k++) {
          const x = (k + z * 0.65) / columns;
          const y = project(x);
          const hot = 0.24 + 0.58 * depth + 0.18 * Math.sin(8 * z + 18 * x);
          const a = (0.52 + 0.48 * rand()) * hot * falloff(x);
          const r = (0.42 + 0.58 * rand()) * (0.7 + z * 0.62);
          ctx.fillStyle = "rgba(" + col + "," + a + ")";
          ctx.beginPath();
          ctx.arc(x * w, y, r, 0, Math.PI * 2);
          ctx.fill();
          if (rand() > 0.98)
            glow(x * w, y, 3, "rgba(166,124,255," + a * 0.43 + ")");
        }
      }
    };
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);
  return <canvas className="wave" aria-hidden ref={ref} />;
}
