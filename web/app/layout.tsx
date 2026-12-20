import "@fontsource/eczar/latin-400.css";
import "@fontsource/eczar/latin-500.css";
import "@fontsource/eczar/latin-600.css";
import "@fontsource/eczar/latin-ext-400.css";
import "@fontsource/mukta/latin-400.css";
import "@fontsource/mukta/latin-500.css";
import "@fontsource/mukta/latin-600.css";
import "@fontsource/mukta/latin-ext-400.css";
import "./globals.css";
import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import { Header } from "@/components/Header";

export const metadata: Metadata = {
  title: { default: "LexRAG: ask what Indian law says", template: "%s | LexRAG" },
  description: "Ask a question and read the section that answers it. Covers the Constitution of India, BNS, BNSS and BSA.",
};
export const viewport: Viewport = { themeColor: "#ffffff", colorScheme: "light" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en-IN">
      <body>
        <a className="skip" href="#main">
          Skip to content
        </a>
        <Header />
        {children}
      </body>
    </html>
  );
}
