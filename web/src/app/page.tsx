"use client";
import { useEffect, useState } from "react";
import {
  AudioLines,
  BookOpenText,
  Cpu,
  GraduationCap,
  Languages,
  Moon,
  Sun,
  RefreshCw,
} from "lucide-react";
import { Training, Alphabet, Architecture } from "./tools";
import { Studio, api, type Caps } from "./studio";

export default function Home() {
  const [english, language] = useState(false);
  const [dark, theme] = useState(false);
  const [recording, setRecording] = useState(false);
  const [tab, select] = useState(0);
  const [caps, set] = useState<Caps | null>();
  const [refresh, check] = useState(0);
  useEffect(() => {
    language(localStorage.getItem("lang") === "en");
    theme(localStorage.getItem("theme") === "dark");
  }, []);
  useEffect(() => {
    document.documentElement.lang = english ? "en" : "fa";
    document.documentElement.dir = english ? "ltr" : "rtl";
  }, [english]);
  useEffect(() => {
    const controller = new AbortController();
    let mounted = true;
    const timer = setTimeout(() => controller.abort(), 5000);
    set(undefined);
    fetch(api + "/api/health", { signal: controller.signal, cache: "no-store" })
      .then((res) => res.json())
      .then((data) => mounted && set(data.capabilities ?? null))
      .catch(() => mounted && set(null))
      .finally(() => clearTimeout(timer));
    return () => {
      mounted = false;
      clearTimeout(timer);
      controller.abort();
    };
  }, [refresh]);
  const t = (fa: string, en: string) => (english ? en : fa);
  const tabs = [
    t("استودیو", "Studio"),
    t("آموزش مدل", "Training"),
    t("آزمایشگاه متن", "Text lab"),
    t("معماری", "Architecture"),
  ];
  const ready = caps?.model && caps.asr;
  return (
    <div
      dir={english ? "ltr" : "rtl"}
      className={dark ? "shell dark" : "shell"}
    >
      <header>
        <div className="wrap">
          <div className="brand">
            <div>
              <AudioLines />
            </div>
            {t("نگاره", "Negareh")}
            <small>STUDIO</small>
          </div>
          <nav aria-label={t("ابزارها", "Tools")}>
            {[AudioLines, GraduationCap, BookOpenText, Cpu].map((Icon, i) => (
              <button
                key={i}
                aria-current={tab === i ? "page" : undefined}
                disabled={recording && tab !== i}
                onClick={() => select(i)}
              >
                <Icon />
                {tabs[i]}
              </button>
            ))}
          </nav>
          <div className="prefs">
            <button
              onClick={() => {
                language(!english);
                localStorage.setItem("lang", english ? "fa" : "en");
              }}
            >
              <Languages />
              {english ? "فارسی" : "EN"}
            </button>
            <button
              aria-label={t("تغییر پوسته", "Toggle theme")}
              onClick={() => {
                theme(!dark);
                localStorage.setItem("theme", dark ? "light" : "dark");
              }}
            >
              {dark ? <Sun /> : <Moon />}
            </button>
          </div>
        </div>
      </header>
      <main className="wrap">
        <div className="heading">
          <div>
            <h1>
              {tab === 0
                ? t("تبدیل گفتار به متن", "Speech to text")
                : tabs[tab]}
            </h1>
            <p>
              {
                [
                  t(
                    "صدای فارسی را به متن و زیرنویس قابل ویرایش تبدیل کنید.",
                    "Turn Persian audio into editable transcripts and subtitles.",
                  ),
                  t(
                    "دستور آموزش مدل را برای مجموعه‌دادهٔ خودتان بسازید.",
                    "Build a training command for your dataset.",
                  ),
                  t(
                    "نویسه‌های فارسی را با الفبای مدل تطبیق دهید.",
                    "Check Persian characters against the model vocabulary.",
                  ),
                  t("مشخصات مدل صوتی نگاره", "Acoustic model specifications"),
                ][tab]
              }
            </p>
          </div>
          <button
            className="health"
            title={t("بررسی دوبارهٔ اتصال", "Check connection again")}
            disabled={caps === undefined}
            onClick={() => check(refresh + 1)}
          >
            <i className={ready ? "ready" : ""} />
            {caps === undefined
              ? t("در حال بررسی", "Checking")
              : !caps
                ? t("سرور قطع است", "API offline")
                : ready
                  ? t("مدل یافت شد", "Model detected")
                  : t("نیاز به راه‌اندازی", "Setup required")}
            <RefreshCw />
          </button>
        </div>
        <div hidden={tab !== 0}>
          <Studio
            caps={caps}
            t={t}
            recording={recording}
            setRecording={setRecording}
          />
        </div>
        <div hidden={tab !== 1}>
          <Training t={t} />
        </div>
        <div hidden={tab !== 2}>
          <Alphabet t={t} />
        </div>
        {tab === 3 && <Architecture t={t} />}
        <footer>
          <span dir="ltr">NEGAREH / 2.0</span>
          <span dir="ltr">Wav2Vec2 · XLSR-53 &nbsp; / &nbsp; 16 kHz</span>
        </footer>
      </main>
    </div>
  );
}
