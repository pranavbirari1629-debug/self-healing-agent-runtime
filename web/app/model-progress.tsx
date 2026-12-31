"use client";
import { useEffect, useRef, useState } from "react";
import { Timer, X } from "lucide-react";
import type { LiveState } from "../lib/shar/live";
import Orb from "./orb";

export default function ModelProgress({
  live,
  primary,
  backup,
  simulation,
  cancel,
}: {
  live: LiveState;
  primary: string;
  backup: string;
  simulation: boolean;
  cancel: () => void;
}) {
  const [now, tick] = useState(Date.now);
  const output = useRef<HTMLPreElement>(null);
  const follow = useRef(true);
  useEffect(() => {
    const id = window.setInterval(() => tick(Date.now()), 250);
    return () => window.clearInterval(id);
  }, []);
  useEffect(() => {
    const box = output.current;
    if (!box) {
      follow.current = true;
      return;
    }
    if (follow.current) box.scrollTop = box.scrollHeight;
  }, [live.draft]);
  const elapsed = Math.max(0, now - live.started);
  const receiving = !!live.draft;
  const switched = !simulation && live.model !== primary;
  const combined = live.turn < 0;
  const heading = receiving
    ? "Receiving answer"
    : live.tool
      ? "Running " + live.tool
      : live.turn === 0
        ? "Connecting to SHAR"
        : switched
          ? "Waiting for backup"
          : "Waiting for Gemini";
  return (
    <section className={"live-run" + (receiving ? " receiving" : "")}>
      <div className="live-status">
        <div className="line live-controls">
          <button className="secondary" onClick={cancel}>
            <X />
            Stop waiting
          </button>
          <span className="meta chips">
            <Timer />
            {Math.floor(elapsed / 1000)} s elapsed
          </span>
        </div>
        <h2 role="status">
          {simulation && !receiving ? "Preparing sample reply" : heading}
        </h2>
        <p>
          {simulation
            ? "Simulation · No Gemini requests"
            : combined
              ? "Primary model · " + primary
              : live.model +
                (switched
                  ? " · Backup model"
                  : live.turn > 1
                    ? " · Request " + live.turn
                    : "")}
        </p>
        {!simulation && !live.tool && (
          <>
            {live.turn > 0 && (
              <div className="time-track" aria-hidden>
                <div
                  style={{
                    width: Math.min(100, (elapsed * 100) / live.limit) + "%",
                  }}
                />
              </div>
            )}
            <small>
              {live.turn <= 0
                ? "45 s limit per model request · 150 s overall limit"
                : elapsed >= live.limit
                  ? "Waiting for the final status…"
                  : Math.ceil(live.limit / 1000) + " s limit per model request"}
            </small>
          </>
        )}
        {!receiving && <Orb active />}
        {receiving && (
          <>
            <pre
              ref={output}
              onScroll={(e) => {
                const box = e.currentTarget;
                follow.current =
                  box.scrollHeight - box.scrollTop - box.clientHeight < 32;
              }}
            >
              {live.draft}
            </pre>
            <small>
              Live preview · Incomplete text is discarded if the run stops.
            </small>
          </>
        )}
        {switched && (
          <p className="lilac">
            {primary} returned a server error. SHAR switched to the approved
            backup.
          </p>
        )}
        {!simulation && !receiving && elapsed >= 10000 && (
          <p className="slow-note">
            {live.turn === 0
              ? "The server has not confirmed the request yet."
              : live.turn === 1 && !switched && backup
                ? "A slow response alone does not trigger the backup."
                : "No answer has arrived yet."}{" "}
            You can stop waiting and keep your prompt. A request already sent
            may still finish.
          </p>
        )}
      </div>
    </section>
  );
}
