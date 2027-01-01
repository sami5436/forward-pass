import { readFileSync } from "node:fs";
import { ImageResponse } from "next/og";

// Read at module load so the image is built once, as a static file.
const map = readFileSync("public/maps/head4.png").toString("base64");

export const alt = "Forward Pass. A red and white error map of every sum a transformer gets wrong with one attention head switched off.";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

export default function Image() {
  return new ImageResponse(
    <div style={{ width: 1200, height: 630, display: "flex", background: "#fff", color: "#161d4f" }}>
      <div style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", width: 570, padding: 56 }}>
        <div style={{ fontSize: 34 }}>Forward Pass</div>
        <div style={{ fontSize: 62, lineHeight: 1.08, letterSpacing: -1.5 }}>
          This transformer adds perfectly, until you switch off one head.
        </div>
        <div style={{ fontSize: 28, color: "#555c86" }}>Trained from scratch in C++</div>
      </div>
      <img alt="" width={630} height={630} src={`data:image/png;base64,${map}`} />
    </div>,
    size,
  );
}
