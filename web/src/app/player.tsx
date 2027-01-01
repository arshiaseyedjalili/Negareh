import { useEffect, useRef, useState } from "react";
import { Mic, Square, Pause, Play, RotateCcw, RotateCw } from "lucide-react";
import { timestamp } from "./transcript";

export type Translate = (fa: string, en: string) => string;

export function Player({
  file,
  t,
  audio,
  time,
  onTime,
}: {
  file: File;
  t: Translate;
  audio: React.RefObject<HTMLAudioElement | null>;
  time: number;
  onTime: (n: number) => void;
}) {
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [failed, setFailed] = useState(false);
  const [rate, setRate] = useState(1);
  const [bars, setBars] = useState<number[]>([]);
  const attempt = useRef(false);
  useEffect(() => {
    const el = audio.current!;
    const url = URL.createObjectURL(file);
    el.src = url;
    let active = true;
    // Long recordings retain native streaming playback without a full PCM copy.
    if (file.size < 24 * 1024 * 1024 && window.AudioContext) {
      const context = new AudioContext({ sampleRate: 16000 });
      file
        .arrayBuffer()
        .then((buffer) => context.decodeAudioData(buffer))
        .then((decoded) => {
          if (!active) return;
          const data = decoded.getChannelData(0);
          const size = Math.max(1, Math.floor(data.length / 180));
          const peaks = Array.from({ length: 180 }, (_, i) => {
            let peak = 0;
            for (let j = i * size; j < (i + 1) * size && j < data.length; j++)
              peak = Math.max(peak, Math.abs(data[j]));
            return peak;
          });
          const max = Math.max(0.001, ...peaks);
          setBars(peaks.map((p) => Math.max(3, 100 * Math.sqrt(p / max))));
        })
        .catch(() => {})
        .finally(() => context.close());
    }
    return () => {
      active = false;
      el.pause();
      el.removeAttribute("src");
      el.load();
      URL.revokeObjectURL(url);
    };
  }, [audio, file]);
  function seek(n: number) {
    if (duration)
      audio.current!.currentTime = Math.min(duration, Math.max(0, n));
  }
  function toggle() {
    const el = audio.current!;
    if (el.paused) el.play().catch(() => setFailed(true));
    else el.pause();
  }
  const pct = duration ? (time / duration) * 100 : 0;
  return (
    <div dir="ltr" className="player">
      <audio
        ref={audio}
        preload="metadata"
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onDurationChange={(e) => {
          const el = e.currentTarget;
          if (Number.isFinite(el.duration)) setDuration(el.duration);
          else if (el.duration === Infinity && !attempt.current) {
            attempt.current = true;
            el.currentTime = 1e10;
            el.addEventListener(
              "seeked",
              () => {
                el.currentTime = 0;
              },
              { once: true },
            );
          }
        }}
        onTimeUpdate={(e) => {
          if (e.currentTarget.currentTime < 1e9)
            onTime(e.currentTarget.currentTime);
        }}
        onError={(e) => {
          if (e.currentTarget.hasAttribute("src")) setFailed(true);
        }}
      />
      {failed ? (
        <p>
          {t(
            "مرورگر امکان پخش این فایل را ندارد.",
            "Browser preview unavailable for this file.",
          )}
        </p>
      ) : (
        <>
          <div className="timeline">
            {bars.map((h, i) => (
              <i
                key={i}
                style={{
                  height: h + "%",
                  background:
                    (i / bars.length) * 100 < pct ? "#6ef0d3" : "#7ba1aa",
                }}
              />
            ))}
            <input
              aria-label={t("زمان پخش", "Playback position")}
              type="range"
              min="0"
              max={duration}
              value={Math.min(duration, time)}
              step=".01"
              onChange={(e) => seek(+e.target.value)}
            />
          </div>
          <div className="transport">
            <code>{timestamp(time).slice(0, 8)}</code>
            <button
              aria-label={t("پنج ثانیه عقب", "Back five seconds")}
              onClick={() => seek(time - 5)}
            >
              <RotateCcw />
            </button>
            <button
              className="play"
              aria-label={playing ? t("مکث", "Pause") : t("پخش", "Play")}
              onClick={toggle}
            >
              {playing ? <Pause /> : <Play />}
            </button>
            <button
              aria-label={t("پنج ثانیه جلو", "Forward five seconds")}
              onClick={() => seek(time + 5)}
            >
              <RotateCw />
            </button>
            <code>{timestamp(duration).slice(0, 8)}</code>
            <button
              onClick={() => {
                const next = rate >= 2 ? 0.75 : rate + 0.25;
                audio.current!.playbackRate = next;
                setRate(next);
              }}
              aria-label={t("سرعت پخش", "Playback speed")}
            >
              {rate}×
            </button>
          </div>
        </>
      )}
    </div>
  );
}

export function Recorder({
  t,
  save,
  onBusy,
}: {
  t: Translate;
  save: (file: File) => void;
  onBusy: (busy: boolean) => void;
}) {
  const ref = useRef<MediaRecorder | null>(null);
  const [state, set] = useState<"idle" | "asking" | "recording" | "error">(
    "idle",
  );
  const [seconds, tick] = useState(0);
  useEffect(
    () => () => {
      const r = ref.current;
      if (r) {
        r.onstop = null;
        r.stream.getTracks().forEach((track) => track.stop());
      }
    },
    [],
  );
  useEffect(() => {
    if (state === "recording") {
      const timer = setInterval(() => tick((s) => s + 1), 1000);
      return () => clearInterval(timer);
    }
  }, [state]);
  async function start() {
    if (state === "recording") {
      ref.current?.stop();
      return;
    }
    set("asking");
    onBusy(true);
    let stream: MediaStream | undefined;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      ref.current = recorder;
      const parts: Blob[] = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size) parts.push(e.data);
      };
      recorder.onstop = () => {
        recorder.stream.getTracks().forEach((track) => track.stop());
        const type = recorder.mimeType;
        const ext = type.includes("mp4")
          ? "m4a"
          : type.includes("ogg")
            ? "ogg"
            : "webm";
        if (parts.length)
          save(new File(parts, "negareh-" + Date.now() + "." + ext, { type }));
        set(parts.length ? "idle" : "error");
        onBusy(false);
      };
      recorder.start(1000);
      tick(0);
      set("recording");
    } catch {
      stream?.getTracks().forEach((track) => track.stop());
      set("error");
      onBusy(false);
    }
  }
  return (
    <>
      <button className="record" disabled={state === "asking"} onClick={start}>
        {state === "recording" ? (
          <>
            <Square fill="currentColor" />
            {t("پایان ضبط", "Stop")} <bdi>{timestamp(seconds).slice(0, 8)}</bdi>
          </>
        ) : (
          <>
            <Mic />
            {state === "asking"
              ? t("در انتظار مجوز", "Allow microphone")
              : t("ضبط صدا", "Record")}
          </>
        )}
      </button>
      {state === "error" && (
        <small role="alert">
          {t(
            "دسترسی به میکروفون و پشتیبانی مرورگر را بررسی کنید.",
            "Check microphone access and browser support.",
          )}
        </small>
      )}
    </>
  );
}
