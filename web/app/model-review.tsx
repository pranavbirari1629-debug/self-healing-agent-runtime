"use client";
import { useState, useEffect } from "react";
import { Paperclip, Send, RefreshCw } from "lucide-react";
import type { Trace } from "../lib/shar/runtime";

type ReviewProps = {
  model: string;
  backup: string;
  prompt: string;
  filename?: string;
  auto: boolean;
  concise?: boolean;
  retry: boolean;
  approve: (quick: boolean) => void;
  cancel: () => void;
};

export function ModelReview({
  model,
  backup,
  prompt,
  filename,
  auto,
  concise = false,
  retry,
  approve,
  cancel,
}: ReviewProps) {
  const [quick, setQuick] = useState(concise);
  return (
    <>
      <div className="review-prompt">
        <p>{prompt}</p>
        {filename && (
          <small className="chips">
            <Paperclip />
            {filename}
          </small>
        )}
      </div>
      <dl className="review-models">
        <dt>Send to</dt>
        <dd>{model}</dd>
        <dt>Backup</dt>
        <dd>{backup || "Off"}</dd>
      </dl>
      <label className="quick-reply">
        <input
          type="checkbox"
          checked={quick}
          onChange={(e) => setQuick(e.target.checked)}
        />
        <span>
          <b>Quick reply</b>
          <small>Ask for a concise answer without planner tools.</small>
        </span>
      </label>
      <p>
        SHAR will send the prompt{filename ? " and attachment" : ""} to Gemini.{" "}
        {auto && !quick
          ? "Auto can make up to three requests and share tool results with Gemini."
          : "This model will receive one request without tools."}
      </p>
      {backup && (
        <p>
          Only if the first request returns HTTP 500, 502 or 503 without a wait
          instruction, SHAR may send the same input to the backup once without
          tools.
        </p>
      )}
      <p className="review-fees">
        {retry && "This is a new run. "}Each request may incur charges.
      </p>
      <div className="line wrap">
        <button className="secondary" onClick={cancel}>
          Cancel
        </button>
        <button className="primary" onClick={() => approve(quick)}>
          <Send />
          Send to Gemini
        </button>
      </div>
    </>
  );
}

export function RetryButton({
  run,
  model,
  start,
}: {
  run: Trace;
  model: string;
  start: () => void;
}) {
  const attempt = run.attempts.at(-1);
  const delay =
    attempt?.name === model ? attempt.provider?.retryAfterSeconds : undefined;
  const deadline = delay ? Date.parse(run.time) + delay * 1000 : 0;
  const [now, setNow] = useState(Date.now);
  const remaining = Math.ceil((deadline - now) / 1000);
  const blocked = remaining > 0;
  useEffect(() => {
    if (!blocked) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [blocked]);
  return (
    <button className="primary" onClick={start} disabled={blocked}>
      <RefreshCw />
      {blocked ? "Wait " + remaining + " s" : "Try again"}
    </button>
  );
}
