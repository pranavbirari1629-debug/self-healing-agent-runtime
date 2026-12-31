"use client";
import { useState, useEffect } from "react";
import { CircleCheck, AlertTriangle, Radio, Square } from "lucide-react";
import type { ReplyStatus } from "../lib/shar/connection";
export default function ReplyCheck({
  status,
  started,
  run,
  cancel,
  streaming,
}: {
  status?: ReplyStatus;
  started: number;
  run: () => void;
  cancel: () => void;
  streaming: boolean;
}) {
  const [now, setNow] = useState(Date.now);
  const pending = started > 0;
  const remaining = Math.max(
    0,
    Math.ceil(((status?.waitUntil ?? 0) - now) / 1000),
  );
  const tick = pending || remaining > 0;
  useEffect(() => {
    setNow(Date.now());
    if (!tick) return;
    const id = window.setInterval(() => setNow(Date.now()), 500);
    return () => window.clearInterval(id);
  }, [tick, started, status?.time]);
  const good = status?.received;
  return (
    <section className="reply-check">
      <div
        role="status"
        className={pending || !status ? "lilac" : good ? "teal" : "peach"}
      >
        {pending || !status ? (
          <Radio />
        ) : good ? (
          <CircleCheck />
        ) : (
          <AlertTriangle />
        )}
        <b>
          {pending
            ? "Waiting for a reply · " +
              Math.max(0, Math.floor((now - started) / 1000)) +
              " s"
            : !status
              ? "Models loaded · Reply untested"
              : good
                ? "Reply received"
                : "Last request failed"}
        </b>
      </div>
      {pending ? (
        <p>
          Waiting up to 45 seconds for Gemini. Stopping the wait may leave a
          request in progress.
        </p>
      ) : (
        <>
          {status && (
            <p>
              {status.message} · {new Date(status.time).toLocaleTimeString()}
            </p>
          )}
          {status && !good && (
            <p>
              {streaming
                ? "If streaming fails, switch off Live answers or choose a different model."
                : "Check access or try another model from the list."}
            </p>
          )}
          <p>
            Test with “Reply with only the word READY.” This sends one request
            to the selected model and may incur a charge. No backup or tools.
          </p>
        </>
      )}
      {pending ? (
        <button className="secondary" onClick={cancel}>
          <Square /> Stop waiting
        </button>
      ) : (
        <button className="secondary" disabled={remaining > 0} onClick={run}>
          <Radio />
          {remaining > 0 ? "Wait " + remaining + " s" : "Test reply"}
        </button>
      )}
    </section>
  );
}
