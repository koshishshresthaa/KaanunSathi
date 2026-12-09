import type { Metadata, Viewport } from "next";
import { Fraunces, Geist, Noto_Serif_Devanagari } from "next/font/google";
import "./globals.css";

const sans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const display = Fraunces({ variable: "--font-fraunces", subsets: ["latin"], axes: ["opsz", "SOFT"] });
const deva = Noto_Serif_Devanagari({ variable: "--font-noto-deva", subsets: ["devanagari"], weight: ["400", "600"] });

export const metadata: Metadata = {
  title: "KaanunSathi · Your friend for law-related questions",
  description:
    "Ask questions about Nepali law in your own words and get clear answers based on the official acts. Covers the Labour Act, Passport Act and Election Commission Act.",
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#F7F5F0" },
    { media: "(prefers-color-scheme: dark)", color: "#0D1117" },
  ],
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${sans.variable} ${display.variable} ${deva.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col bg-paper font-sans text-ink dark:bg-night dark:text-paper">
        {children}
      </body>
    </html>
  );
}
