import { useState } from "react";
import {
  Check,
  Copy,
  Terminal,
  Cpu,
  TextCursorInput,
  Layers,
} from "lucide-react";
import type { Translate } from "./player";
import vocab from "../../../config/vocab.json";
import config from "../../../config/config.json";

export function CopyButton({ value, t }: { value: string; t: Translate }) {
  const [state, set] = useState("");
  return (
    <button
      disabled={!value}
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(value);
          set("ok");
        } catch {
          set("error");
        }
        setTimeout(() => set(""), 2200);
      }}
    >
      {state === "ok" ? <Check /> : <Copy />}
      {state === "ok"
        ? t("کپی شد", "Copied")
        : state === "error"
          ? t("کپی نشد", "Copy failed")
          : t("کپی", "Copy")}
    </button>
  );
}

export function Training({ t }: { t: Translate }) {
  const [params, set] = useState(["20", "4", "4", "0.0001"]);
  const [freeze, setFreeze] = useState(true);
  const [resume, setResume] = useState("");
  const [dry, setDry] = useState(true);
  const valid =
    params.every(
      (x, i) =>
        Number.isFinite(+x) && +x > 0 && (i === 3 || Number.isSafeInteger(+x)),
    ) && !/["$\x60\\!\r\n]/.test(resume);
  const command = [
    "negareh train --base-model ./Model",
    "--train-manifest ./dataset/splits/train.csv --val-manifest ./dataset/splits/val.csv",
    "--epochs " +
      Number(params[0]) +
      " --batch-size " +
      Number(params[1]) +
      " --grad-accum " +
      Number(params[2]) +
      " --lr " +
      Number(params[3]),
    freeze ? "" : "--no-freeze-cnn",
    resume ? '--resume "' + resume + '"' : "",
    "--out ./checkpoints/negareh-v2",
    dry ? "--dry-run" : "",
  ]
    .filter(Boolean)
    .join(" ");
  const script = [
    "# Prepare audio, then fill in the transcript column before splitting.",
    "negareh prepare --media-dir ./media --out ./dataset",
    "negareh prepare --manifest ./dataset/manifest.csv --out ./dataset/splits",
    command,
    "# After training, point --checkpoint to your saved weights.",
    "negareh eval --manifest ./dataset/splits/test.csv --checkpoint ./checkpoints/negareh-v2/best_model.pth",
    "negareh export --checkpoint ./checkpoints/negareh-v2/best_model.pth --format onnx --out ./exports/negareh.onnx",
  ].join("\n\n");
  return (
    <div className="columns">
      <section className="card padded">
        <h2>
          <Layers />
          {t("پارامترهای آموزش", "Training parameters")}
        </h2>
        {params.map((v, i) => (
          <label className="field" key={i}>
            {
              [
                t("تعداد دوره", "Epochs"),
                t("اندازهٔ دسته", "Batch size"),
                t("انباشت گرادیان", "Gradient accumulation"),
                t("نرخ یادگیری", "Learning rate"),
              ][i]
            }
            <input
              type="number"
              dir="ltr"
              step={i === 3 ? "any" : 1}
              min={i === 3 ? 0 : 1}
              value={v}
              onChange={(e) =>
                set(params.map((x, j) => (i === j ? e.target.value : x)))
              }
            />
          </label>
        ))}
        <label className="field">
          {t("ادامه از فایل", "Resume checkpoint")}
          <input
            dir="ltr"
            placeholder="./epoch.pth"
            value={resume}
            onChange={(e) => setResume(e.target.value)}
          />
        </label>
        <label className="check">
          <input
            type="checkbox"
            checked={freeze}
            onChange={(e) => setFreeze(e.target.checked)}
          />
          {t("ثابت نگه داشتن CNN", "Freeze CNN")}
        </label>
        <label className="check">
          <input
            type="checkbox"
            checked={dry}
            onChange={(e) => setDry(e.target.checked)}
          />
          {t("فقط اعتبارسنجی، بدون آموزش", "Dry run only")}
        </label>
      </section>
      <section className="card padded">
        <div className="row">
          <h2>
            <Terminal />
            {t("دستورهای ترمینال", "CLI workflow")}
          </h2>
          <CopyButton value={valid ? command : ""} t={t} />
        </div>
        <p>
          {t(
            "دکمهٔ کپی فقط دستور آموزش را برمی‌دارد. مراحل را جداگانه اجرا کنید و پیش از تقسیم داده، متن هر قطعه را وارد کنید.",
            "Copy takes only the training command. Run steps separately and label the audio before splitting.",
          )}
        </p>
        {valid ? (
          <pre dir="ltr">{script}</pre>
        ) : (
          <p role="alert">
            {t(
              "مقادیر مثبت و مسیر ساده با / وارد کنید.",
              "Use positive numbers and a simple path with forward slashes.",
            )}
          </p>
        )}
      </section>
    </div>
  );
}

export function Alphabet({ t }: { t: Translate }) {
  const [raw, set] = useState("نگاره، صداي فارسی را به متن تبديل می‌کند.");
  const normalized = raw
    .replace(/ك/g, "ک")
    .replace(/[يى]/g, "ی")
    .replace(/[ۀة]/g, "ه")
    .replace(/[أإٱ]/g, "ا")
    .replace(/ؤ/g, "و")
    .replace(/[ءـ\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]/g, "")
    .replace(/[.,!?;:«»"'()[\]{}\-_–—/\\@#$%^&*+=~\x60|؟،؛…]+/g, " ")
    .replace(/\u200c+/g, "‌")
    .replace(/\s*\u200c\s*/g, "‌")
    .replace(/\s+/g, " ")
    .trim();
  const unknown = [
    ...new Set(
      Array.from(normalized).filter((x) => x !== " " && !(x in vocab)),
    ),
  ];
  return (
    <div className="columns">
      <section className="card padded">
        <h2>
          <TextCursorInput />
          {t("پاک‌سازی متن", "Normalize text")}
        </h2>
        <textarea
          dir="rtl"
          aria-label={t("متن فارسی", "Persian text")}
          rows={5}
          value={raw}
          onChange={(e) => set(e.target.value)}
        />
        <div className="row">
          <strong>{t("متن استاندارد", "Normalized")}</strong>
          <CopyButton value={normalized} t={t} />
        </div>
        <p dir="rtl">{normalized}</p>
        {unknown.length > 0 && (
          <p>
            {t("خارج از الفبا", "Outside vocabulary")} · {unknown.join(" ")}
          </p>
        )}
      </section>
      <section className="card padded">
        <h2>{t("الفبای مدل", "Model vocabulary")} · CTC</h2>
        <div className="vocab" dir="ltr">
          {Object.entries(vocab)
            .sort((a, b) => a[1] - b[1])
            .map(([token, id]) => (
              <div key={id}>
                <small>{id}</small>
                {token === "‌" ? "ZWNJ" : token}
              </div>
            ))}
        </div>
      </section>
    </div>
  );
}

export function Architecture({ t }: { t: Translate }) {
  return (
    <section className="card padded">
      <h2>
        <Cpu />
        Wav2Vec2 · XLSR-53
      </h2>
      <p>
        {t(
          "مدل بازشناسی گفتار فارسی نگاره، به سفارش شورای عالی آموزش و پرورش ایران در سال ۱۳۹۹",
          "Negareh Persian speech recognition, commissioned by the Supreme Council of Education of Iran in 1399 SH.",
        )}
      </p>
      <div className="specs">
        {[
          [t("ورودی", "Input"), "16 kHz · Mono PCM"],
          [
            t("استخراج ویژگی", "Feature encoder"),
            config.conv_stride.length +
              " CNN · ×" +
              config.conv_stride.reduce((a, b) => a * b),
          ],
          [
            t("رمزگذار", "Encoder"),
            config.num_hidden_layers + " × Transformer",
          ],
          [t("بُعد پنهان", "Hidden size"), config.hidden_size],
          [t("سرهای توجه", "Attention heads"), config.num_attention_heads],
          [t("خروجی", "Output"), Object.keys(vocab).length + " CTC tokens"],
        ].map(([label, v]) => (
          <div key={label}>
            <small>{label}</small>
            <b dir="ltr">{v}</b>
          </div>
        ))}
      </div>
    </section>
  );
}
