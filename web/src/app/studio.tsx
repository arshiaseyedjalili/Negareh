import { useMemo, useEffect, useRef, useState } from "react";
import {
  ArrowUpFromLine,
  AudioLines,
  CircleHelp,
  Download,
  FileAudio,
  FileText,
  LoaderCircle,
  LockKeyhole,
  SlidersHorizontal,
  X,
} from "lucide-react";
import { Player, Recorder, type Translate } from "./player";
import { CopyButton } from "./tools";
import { timestamp, serialize, type Format, type Segment } from "./transcript";

export const api =
  process.env.NEXT_PUBLIC_NEGAREH_API ?? "http://127.0.0.1:8090";
export type Caps = {
  model: boolean;
  asr: boolean;
  ffmpeg: boolean;
  silero: boolean;
  kenlm: boolean;
  lm_file: boolean;
};
const formats: Format[] = ["srt", "vtt", "txt", "json"];

function Wave() {
  return (
    <svg
      className="wave"
      viewBox="0 -22 900 240"
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="wave">
          <stop stopColor="#0d938a" />
          <stop offset=".3" stopColor="#65ffe1" />
          <stop offset=".58" stopColor="#70ddee" />
          <stop offset=".82" stopColor="#adacfc" />
          <stop offset="1" stopColor="#576889" />
        </linearGradient>
      </defs>
      {Array.from({ length: 39 }, (_, i) => {
        const a = i / 38;
        return (
          <path
            key={i}
            d={`M-15 97 C85 ${108 - 55 * a} 135 ${20 + 156 * a} 236 ${103 - 26 * a} S359 ${-93 + 365 * a} 452 ${91 + 24 * a} S589 ${267 - 345 * a} 686 ${99 - 23 * a} S804 ${44 + 95 * a} 915 98`}
            fill="none"
            stroke="url(#wave)"
            strokeWidth={i % 6 === 0 ? 1.5 : 0.85}
            opacity={0.24 + 0.52 * Math.pow(Math.cos(i * 0.12), 2)}
          />
        );
      })}
    </svg>
  );
}

export function Studio({
  t,
  caps,
  recording,
  setRecording,
}: {
  recording: boolean;
  setRecording: (value: boolean) => void;
  t: Translate;
  caps: Caps | null | undefined;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [revision, bump] = useState(0);
  const [time, setTime] = useState(0);
  const [vad, setVad] = useState("rms");
  const [decoder, setDecoder] = useState("greedy");
  const [beam, setBeam] = useState(100);
  const [format, setFormat] = useState<Format>("srt");
  const [segments, setSegments] = useState<Segment[]>([]);
  const [stats, setStats] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const [dirty, setDirty] = useState(false);
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const audio = useRef<HTMLAudioElement>(null);
  const abort = useRef<AbortController | null>(null);
  const local =
    !api ||
    ["localhost", "127.0.0.1", "[::1]"].includes(
      new URL(api, "http://localhost").hostname,
    );
  const missing = !caps
    ? t(
        "برای اتصال، negareh serve را اجرا کنید.",
        "Run negareh serve to connect.",
      )
    : !caps.asr || !caps.model
      ? t(
          "مدل یا بستهٔ گفتار پیدا نشد. negareh doctor را اجرا کنید.",
          "Missing model or ASR packages. Run negareh doctor.",
        )
      : file && !caps.ffmpeg && !file.name.toLowerCase().endsWith(".wav")
        ? t(
            "برای این قالب، FFmpeg را نصب کنید.",
            "Install FFmpeg for this format.",
          )
        : vad === "silero" && !caps.silero
          ? t("بستهٔ Silero نصب نیست.", "Silero is unavailable.")
          : decoder === "kenlm" && !(caps.kenlm && caps.lm_file)
            ? t("مدل KenLM آماده نیست.", "KenLM is unavailable.")
            : "";
  useEffect(() => {
    if (!dirty) return;
    function warn(e: BeforeUnloadEvent) {
      e.preventDefault();
      e.returnValue = true;
    }
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);
  useEffect(() => () => abort.current?.abort(), []);
  function discard() {
    return (
      !dirty ||
      confirm(t("تغییرات ذخیره‌نشده حذف شوند؟", "Discard unsaved edits?"))
    );
  }
  function choose(f: File | null) {
    if (busy || recording || !discard()) return;
    setFile(f);
    setSegments([]);
    setTime(0);
    setError("");
    setStats("");
    setDirty(false);
    bump((n) => n + 1);
  }
  async function run() {
    if (!file || busy || missing || !discard()) return;
    const controller = new AbortController();
    abort.current = controller;
    setBusy(true);
    setError("");
    setSegments([]);
    setStats("");
    setDirty(false);
    try {
      const body = new FormData();
      body.append("file", file);
      const params = new URLSearchParams({
        fmt: "json",
        vad,
        decoder,
        beam_width: String(beam),
      });
      const response = await fetch(api + "/api/transcribe?" + params, {
        method: "POST",
        body,
        signal: controller.signal,
      });
      if (!response.ok) {
        setError(response.status === 503 ? "setup" : "media");
        return;
      }
      const data = await response.json();
      if (!Array.isArray(data.segments)) throw new Error();
      if (!data.segments.some((s: Segment) => s.text.trim())) {
        setError("empty");
        return;
      }
      setSegments(data.segments);
      setStats(
        [
          data.device,
          "RTF " + data.rtf,
          vad.toUpperCase(),
          decoder === "kenlm" ? "KenLM" : "CTC",
        ].join(" · "),
      );
    } catch {
      if (!controller.signal.aborted) setError("network");
    } finally {
      setBusy(false);
    }
  }
  function save(blob: Blob, name: string) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }
  const preview = useMemo(
    () => serialize(segments, format),
    [segments, format],
  );
  return (
    <>
      <div className="workspace">
        <section
          className={"deck" + (over ? " over" : "")}
          onDragOver={(e) => {
            e.preventDefault();
            if (!busy && !recording) setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setOver(false);
            if (e.dataTransfer.files[0]) choose(e.dataTransfer.files[0]);
          }}
        >
          <div className="decktop">
            <span>
              <AudioLines />
              {t("ورودی صدا", "Audio input")}
            </span>
            <code dir="ltr">01 &nbsp; / &nbsp; AUDIO</code>
          </div>
          <input
            hidden
            ref={input}
            type="file"
            accept="audio/*,video/*,.mkv,.flac,.m4a,.ogg,.webm"
            onChange={(e) => {
              if (e.target.files?.[0]) choose(e.target.files[0]);
              e.target.value = "";
            }}
          />
          {!file ? (
            <>
              <Wave />
              <div className="prompt">
                <h2>
                  {recording
                    ? t("ضبط از میکروفون", "Microphone capture")
                    : t(
                        "فایل صوتی یا ویدیو را اینجا رها کنید",
                        "Drop audio or video here",
                      )}
                </h2>
                <code>WAV · MP3 · MP4 · M4A · FLAC · WEBM</code>
              </div>
              <div className="actions">
                {!recording && (
                  <button
                    className="upload"
                    onClick={() => input.current?.click()}
                  >
                    <ArrowUpFromLine />
                    {t("انتخاب فایل", "Choose file")}
                  </button>
                )}
                <Recorder save={choose} t={t} onBusy={setRecording} />
              </div>
            </>
          ) : (
            <>
              <div className="filename">
                <FileAudio />
                <bdi>{file.name}</bdi>
                <button
                  disabled={busy}
                  onClick={() => save(file, file.name)}
                  aria-label={t("ذخیرهٔ صدا", "Save audio")}
                >
                  <Download />
                </button>
                <button
                  disabled={busy}
                  aria-label={t("حذف فایل", "Remove file")}
                  onClick={() => choose(null)}
                >
                  <X />
                </button>
              </div>
              <Player
                key={revision}
                audio={audio}
                file={file}
                time={time}
                onTime={setTime}
                t={t}
              />
              <div className="actions">
                {busy ? (
                  <button
                    className="record"
                    onClick={() => abort.current?.abort()}
                  >
                    <LoaderCircle className="spin" />
                    {t("لغو درخواست", "Cancel request")}
                  </button>
                ) : (
                  <button className="upload" disabled={!!missing} onClick={run}>
                    <AudioLines />
                    {t("تبدیل به متن", "Transcribe")}
                  </button>
                )}
              </div>
            </>
          )}
          <small className="privacy">
            <LockKeyhole />
            {local ? t("پردازش روی این دستگاه", "On-device processing") : api}
          </small>
        </section>
        <section className="card settings">
          <h2>
            <SlidersHorizontal />
            {t("تنظیمات پردازش", "Processing settings")}
          </h2>
          <fieldset disabled={busy}>
            <legend>{t("تشخیص گفتار", "Voice activity detection")}</legend>
            <div className="switch" dir="ltr">
              {["rms", "silero"].map((v) => (
                <button
                  key={v}
                  disabled={v === "silero" && !caps?.silero}
                  aria-pressed={vad === v}
                  onClick={() => setVad(v)}
                >
                  {v === "rms" ? "RMS" : "Silero"}
                </button>
              ))}
            </div>
          </fieldset>
          <fieldset disabled={busy}>
            <legend>{t("رمزگشایی متن", "Text decoder")}</legend>
            <div className="switch" dir="ltr">
              {["greedy", "kenlm"].map((d) => (
                <button
                  key={d}
                  disabled={d === "kenlm" && !(caps?.kenlm && caps.lm_file)}
                  aria-pressed={decoder === d}
                  onClick={() => setDecoder(d)}
                >
                  {d === "greedy" ? "Greedy" : "KenLM"}
                </button>
              ))}
            </div>
          </fieldset>
          {decoder === "kenlm" && (
            <label>
              Beam width · {beam}
              <input
                type="range"
                dir="ltr"
                disabled={busy}
                min="1"
                max="500"
                value={beam}
                onChange={(e) => setBeam(+e.target.value)}
              />
            </label>
          )}
          <details>
            <summary>
              <CircleHelp />
              {t("راهنمای راه‌اندازی", "Setup guide")}
            </summary>
            <p>
              {t(
                "وضعیت نصب را با دستور زیر بررسی کنید. برای Silero و KenLM بسته‌های اختیاری را نصب کنید و مسیر مدل زبانی را در NEGAREH_LM_PATH قرار دهید.",
                "Check setup below. Install the optional packages and set NEGAREH_LM_PATH for KenLM.",
              )}
            </p>
            <pre dir="ltr">
              negareh doctor{"\n"}pip install -e ".[vad,lm]"{"\n"}negareh serve
            </pre>
          </details>
        </section>
      </div>
      {file && missing && (
        <p className="notice" role="status">
          {missing}
        </p>
      )}
      <section className="card transcript">
        <div className="row">
          <h2>
            <FileText />
            {t("متن پیاده‌شده", "Transcript")}
            {segments.length > 0 && <small>{segments.length}</small>}
          </h2>
          <div className="exports">
            <CopyButton t={t} value={segments.map((s) => s.text).join("\n")} />
            <select
              dir="ltr"
              aria-label={t("قالب خروجی", "Export format")}
              value={format}
              onChange={(e) => setFormat(e.target.value as Format)}
            >
              {formats.map((f) => (
                <option key={f} value={f}>
                  {f.toUpperCase()}
                </option>
              ))}
            </select>
            <button
              className="primary"
              disabled={!segments.length}
              onClick={() => {
                save(
                  new Blob([preview], { type: "text/plain;charset=utf-8" }),
                  (file?.name.replace(/\.[^.]*$/, "") || "negareh") +
                    "." +
                    format,
                );
                setDirty(false);
              }}
            >
              <Download />
              {t("دانلود", "Download")}
            </button>
          </div>
        </div>
        {!segments.length ? (
          <div className="empty" role="status">
            {busy ? <LoaderCircle className="spin" /> : <FileText />}
            {busy
              ? t("در حال تبدیل گفتار به متن…", "Transcribing…")
              : error === "empty"
                ? t("گفتاری شناسایی نشد.", "No speech detected.")
                : error === "media"
                  ? t(
                      "فایل پردازش نشد. قالب فایل و مدل را بررسی کنید.",
                      "Check the media format and model setup.",
                    )
                  : error
                    ? t(
                        "اتصال و نصب مدل را با negareh doctor بررسی کنید.",
                        "Check the API and run negareh doctor.",
                      )
                    : t(
                        "پس از پردازش، متن هر بخش را اینجا ویرایش کنید.",
                        "Transcribe a file to edit the timestamped text here.",
                      )}
          </div>
        ) : (
          <>
            <div className="stats" dir="ltr">
              {stats}
            </div>
            {segments.map((s, i) => (
              <div
                className={
                  "segment" +
                  (time >= s.start_s && time < s.end_s ? " current" : "")
                }
                key={i}
              >
                <button
                  dir="ltr"
                  onClick={() => {
                    if (audio.current) {
                      audio.current.currentTime = s.start_s;
                      void audio.current.play().catch(() => {});
                    }
                  }}
                >
                  {timestamp(s.start_s, ".")}
                </button>
                <textarea
                  dir="rtl"
                  aria-label={t("بخش ", "Segment ") + (i + 1)}
                  value={s.text}
                  onChange={(e) => {
                    setDirty(true);
                    setSegments(
                      segments.map((seg, j) =>
                        j === i ? { ...seg, text: e.target.value } : seg,
                      ),
                    );
                  }}
                />
                <small dir="ltr">{(100 * s.confidence).toFixed(1)}%</small>
              </div>
            ))}
            <details>
              <summary>
                {t("پیش‌نمایش خروجی", "Export preview")} ·{" "}
                {format.toUpperCase()}
              </summary>
              <pre dir="ltr">{preview}</pre>
            </details>
          </>
        )}
      </section>
    </>
  );
}
