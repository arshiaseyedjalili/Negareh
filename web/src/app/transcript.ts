export type Segment = {
  index: number;
  start_s: number;
  end_s: number;
  text: string;
  confidence: number;
};
export type Format = "txt" | "srt" | "vtt" | "json";

export function timestamp(seconds: number, separator = ",") {
  const ms = Math.round(Math.max(seconds, 0) * 1000);
  const two = (n: number) => String(Math.floor(n)).padStart(2, "0");
  return (
    two(ms / 3600000) +
    ":" +
    two((ms / 60000) % 60) +
    ":" +
    two((ms / 1000) % 60) +
    separator +
    String(ms % 1000).padStart(3, "0")
  );
}

export function serialize(segments: Segment[], fmt: Format) {
  const lines = segments.map((s) => s.text).filter((t) => t.trim());
  if (fmt === "json")
    return (
      JSON.stringify(
        {
          engine: "Negareh Persian ASR v2.0",
          segments,
          full_text: lines.join(" "),
        },
        null,
        2,
      ) + "\n"
    );
  if (fmt === "txt") return lines.join("\n") + "\n";
  const vtt = fmt === "vtt";
  const time = (n: number) => timestamp(n, vtt ? "." : ",");
  return (
    (vtt ? "WEBVTT\n\n" : "") +
    segments
      .filter((s) => s.text.trim())
      .map(
        (s) =>
          (vtt ? "" : s.index + "\n") +
          time(s.start_s) +
          " --> " +
          time(s.end_s) +
          "\n" +
          s.text.trim().replace(/\n{2,}/g, "\n"),
      )
      .join("\n\n") +
    "\n"
  );
}
