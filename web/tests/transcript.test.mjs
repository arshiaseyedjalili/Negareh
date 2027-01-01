import test from "node:test";
import assert from "node:assert/strict";
import { serialize, timestamp } from "../src/app/transcript.ts";

const segments = [
  {index: 1, start_s: 59.987, end_s: 3601.1, text: "سلام نگاره", confidence: .95},
];

test("subtitle timestamps carry to minutes and hours", () => {
  assert.equal(timestamp(59.9998), "00:01:00,000");
  assert.equal(timestamp(3600.123), "01:00:00,123");
  assert.equal(serialize(segments, "srt"), "1\n00:00:59,987 --> 01:00:01,100\nسلام نگاره\n");
  assert.equal(serialize(segments, "vtt"), "WEBVTT\n\n00:00:59.987 --> 01:00:01.100\nسلام نگاره\n");
});

test("export uses edited Persian text and original confidence", () => {
  const edited = [{...segments[0], text: "می‌نویسم"}];
  const result = JSON.parse(serialize(edited, "json"));
  assert.deepEqual(result.segments, edited);
  assert.equal(result.full_text, "می‌نویسم");
  assert.equal(serialize(edited, "txt"), "می‌نویسم\n");
});
