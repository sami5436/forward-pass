import type { Metadata } from "next";
import { Instrument_Sans, Spline_Sans_Mono } from "next/font/google";
import "./globals.css";

const body = Instrument_Sans({ variable: "--font-body", subsets: ["latin"] });
const digits = Spline_Sans_Mono({ variable: "--font-digits", subsets: ["latin"] });

const host = process.env.VERCEL_PROJECT_PRODUCTION_URL;
const title = "Forward Pass: a transformer you can take apart";
const description =
  "A small transformer trained from scratch in C++ to add. It gets all 1,000,000 sums right. Switch off a part and see exactly what breaks.";

export const metadata: Metadata = {
  metadataBase: new URL(host ? `https://${host}` : "http://localhost:3100"),
  title,
  description,
  alternates: { canonical: "/" },
  openGraph: { title, description, url: "/", siteName: "Forward Pass", type: "website" },
  twitter: { card: "summary_large_image", title, description },
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" data-scroll-behavior="smooth" className={`${body.variable} ${digits.variable} antialiased`}>
      <body>{children}</body>
    </html>
  );
}
