import type { Metadata } from "next";
import "@fontsource-variable/vazirmatn";
import "./globals.css";

export const metadata: Metadata = {
  title:
    "نگاره | Negareh — نخستین مدل بومی تبدیل صوت به متن فارسی (شورای عالی آموزش و پرورش · ۱۳۹۹)",
  description:
    "Iran's First Indigenous Local Persian Speech-to-Text (ASR) Platform & Training Studio — Commissioned by the Supreme Council of Education of Iran (1399 SH). Engineered by Arshia Seyedjalili (ArshiaAi).",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="fa" dir="rtl">
      <body>{children}</body>
    </html>
  );
}
