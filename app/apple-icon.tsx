import { ImageResponse } from "next/og";

export const size = { width: 180, height: 180 };
export const contentType = "image/png";

export default function AppleIcon() {
  return new ImageResponse(
    <div style={{ width: 180, height: 180, display: "flex", background: "#d8232a" }}>
      <svg width="180" height="180" viewBox="0 0 32 32">
        <path d="M13 6h6v7h7v6h-7v7h-6v-7H6v-6h7z" fill="#fff" />
        <path d="M19 6v7h-6zM26 19h-7v-6z" fill="#161d4f" />
      </svg>
    </div>,
    size,
  );
}
